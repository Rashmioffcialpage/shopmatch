from contextlib import asynccontextmanager
from pathlib import Path
import asyncio
import json
import sys

import lightgbm as lgb
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    user_id: str = Field(min_length=1, max_length=100)
    top_k: int = Field(default=10, ge=1, le=50, strict=True)


async def stop_worker(worker: asyncio.subprocess.Process) -> None:
    if worker.returncode is not None:
        await worker.wait()
        return

    try:
        worker.terminate()
    except ProcessLookupError:
        pass

    try:
        await asyncio.wait_for(worker.wait(), timeout=5)
    except asyncio.TimeoutError:
        try:
            worker.kill()
        except ProcessLookupError:
            pass
        await worker.wait()


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = json.loads(
        (MODELS / "content_ranker_config.json").read_text(
            encoding="utf-8"
        )
    )

    ranker = lgb.Booster(
        model_file=str(MODELS / "content_ranker.txt")
    )

    if ranker.feature_name() != config["features"]:
        raise RuntimeError("Ranker feature configuration mismatch")

    worker = await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        str(ROOT / "retrieval_worker.py"),
        cwd=str(ROOT),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )

    app.state.worker = worker
    app.state.ready = False
    app.state.lock = asyncio.Lock()
    app.state.ranker = ranker
    app.state.features = config["features"]

    try:
        stdout = worker.stdout
        stdin = worker.stdin

        if stdout is None or stdin is None:
            raise RuntimeError(
                "Retrieval worker pipes were not created"
            )

        line = await asyncio.wait_for(
            stdout.readline(),
            timeout=600,
        )

        if not line:
            raise RuntimeError(
                "Retrieval worker exited during startup. "
                "Check the terminal output."
            )

        startup = json.loads(line)

        if not isinstance(startup, dict) or startup.get("ready") is not True:
            raise RuntimeError(
                "Retrieval worker failed to initialize. "
                "Check the terminal output."
            )

        app.state.ready = True
        yield

    finally:
        app.state.ready = False
        await stop_worker(worker)


app = FastAPI(
    title="ShopMatch Recommendation API",
    description=(
        "FAISS candidate retrieval followed by "
        "content-aware LightGBM ranking."
    ),
    version="0.2.0",
    lifespan=lifespan,
)


@app.get("/")
def home():
    return {
        "service": "ShopMatch",
        "documentation": "/docs",
    }


@app.get("/health")
def health():
    worker: asyncio.subprocess.Process = app.state.worker

    ready = (
        app.state.ready
        and worker.returncode is None
    )

    if not ready:
        raise HTTPException(
            status_code=503,
            detail="Retrieval worker unavailable",
        )

    return {
        "status": "ok",
        "ranker_loaded": True,
        "recommendation_endpoint_ready": True,
    }


@app.get("/model-info")
def model_info():
    return {
        "model": "Content-aware LightGBM LambdaRank",
        "features": app.state.features,
        "catalog_policy": "Training-observed items only",
        "history_policy": "Frozen at training cutoff",
        "cold_user_policy": (
            "Popularity candidates with learned reranking"
        ),
        "cold_item_support": False,
        "score_type": "Ranking score, not a probability",
    }


@app.post("/recommendations")
async def recommendations(request: RecommendationRequest):
    # Serialize communication with the single retrieval worker.
    async with app.state.lock:
        worker: asyncio.subprocess.Process = app.state.worker

        if not app.state.ready or worker.returncode is not None:
            raise HTTPException(
                status_code=503,
                detail="Retrieval worker unavailable",
            )

        stdin = worker.stdin
        stdout = worker.stdout

        if stdin is None or stdout is None:
            app.state.ready = False
            raise HTTPException(
                status_code=503,
                detail="Retrieval worker pipes unavailable",
            )

        try:
            message = json.dumps(
                {"user_id": request.user_id}
            ) + "\n"

            stdin.write(message.encode("utf-8"))
            await stdin.drain()

            line = await asyncio.wait_for(
                stdout.readline(),
                timeout=30,
            )

            if not line:
                raise RuntimeError("Retrieval worker exited")

            result = json.loads(line)

            if not isinstance(result, dict):
                raise ValueError("Invalid retrieval response")

        except asyncio.CancelledError:
            # A partially completed exchange cannot safely be reused.
            app.state.ready = False
            await stop_worker(worker)
            raise

        except (
            asyncio.TimeoutError,
            ConnectionError,
            RuntimeError,
            ValueError,
            OSError,
        ) as error:
            app.state.ready = False
            await stop_worker(worker)

            raise HTTPException(
                status_code=503,
                detail="Retrieval failed. Restart the API.",
            ) from error

        if "error" in result:
            raise HTTPException(
                status_code=500,
                detail="Candidate generation failed",
            )

        candidates = result.get("candidates")

        if not isinstance(candidates, list):
            raise HTTPException(
                status_code=500,
                detail="Invalid candidate response",
            )

        response_info = {
            "user_id": request.user_id,
            "cohort": result["cohort"],
            "has_user_embedding": result["has_user_embedding"],
            "has_content_profile": result["has_content_profile"],
            "candidate_count": len(candidates),
            "model": "content_two_stage",
            "score_type": "Ranking score, not a probability",
        }

        if not candidates:
            return {
                **response_info,
                "recommendations": [],
            }

        matrix = np.ascontiguousarray(
            [
                [
                    row["features"][name]
                    for name in app.state.features
                ]
                for row in candidates
            ],
            dtype=np.float64,
        )

        if not np.isfinite(matrix).all():
            raise HTTPException(
                status_code=500,
                detail="Invalid candidate features",
            )

        # The lock also prevents overlapping ranker predictions.
        scores = await asyncio.to_thread(
            app.state.ranker.predict,
            matrix,
            num_threads=1,
        )
        scores = np.asarray(scores, dtype=np.float64)

        if scores.shape != (len(candidates),):
            raise HTTPException(
                status_code=500,
                detail="Invalid prediction shape",
            )

        if not np.isfinite(scores).all():
            raise HTTPException(
                status_code=500,
                detail="Invalid ranking scores",
            )

        ordered = sorted(
            zip(candidates, scores),
            key=lambda pair: (
                -float(pair[1]),
                pair[0]["item_id"],
            ),
        )[:request.top_k]

        return {
            **response_info,
            "recommendations": [
                {
                    "rank": rank,
                    "item_id": row["item_id"],
                    "title": row["title"],
                    "score": float(score),
                    "candidate_sources": row["sources"],
                }
                for rank, (row, score) in enumerate(
                    ordered,
                    start=1,
                )
            ],
        }