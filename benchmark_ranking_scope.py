from pathlib import Path
import asyncio
import json
import platform
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent


async def main():
    config = json.loads(
        (ROOT / "models/content_ranker_config.json").read_text()
    )
    features = config["features"]
    ranker = lgb.Booster(
        model_file=str(ROOT / "models/content_ranker.txt")
    )
    if ranker.feature_name() != features:
        raise RuntimeError("Feature order mismatch")

    ids = json.loads(
        (ROOT / "models/retrieval_ids.json").read_text()
    )
    content_ids = json.loads(
        (ROOT / "models/content_ids.json").read_text()
    )["item_ids"]

    item_ids = ids["item_ids"]
    item_lookup = {item: i for i, item in enumerate(item_ids)}
    user_lookup = {
        user: i for i, user in enumerate(ids["user_ids"])
    }
    content_lookup = {
        item: i for i, item in enumerate(content_ids)
    }

    user_vectors = np.load(ROOT / "models/user_vectors.npy")
    item_vectors = np.load(ROOT / "models/item_vectors.npy")
    content_vectors = np.load(ROOT / "models/content_vectors.npy")

    train = pd.read_parquet(ROOT / "data/processed/train.parquet")
    train["user_id"] = train["user_id"].astype(str)
    train["item_id"] = train["item_id"].astype(str)

    popularity = pd.read_parquet(
        ROOT / "data/processed/popularity.parquet"
    ).sort_values(
        ["positive_users", "item_id"],
        ascending=[False, True],
        kind="stable",
    )
    pop_counts = dict(zip(
        popularity["item_id"], popularity["positive_users"]
    ))
    pop_ranks = {
        item: i for i, item in enumerate(
            popularity["item_id"], start=1
        )
    }

    # Select warm users deterministically, without evaluation outcomes.
    users = sorted(user_lookup)[:20]
    histories = {}
    positives = {}
    profiles = {}

    for user in users:
        history = train.loc[train["user_id"].eq(user)]
        histories[user] = set(history["item_id"])
        positives[user] = set(
            history.loc[history["positive"], "item_id"]
        )
        positions = [
            content_lookup[item]
            for item in sorted(positives[user])
            if item in content_lookup
        ]
        profile = None
        if positions:
            vector = content_vectors[positions].mean(axis=0)
            length = float(np.linalg.norm(vector))
            if length > 1e-8:
                profile = vector / length
        profiles[user] = profile

    def build_matrix(user, items, sources):
        embedding_scores = (
            item_vectors[[item_lookup[item] for item in items]]
            @ user_vectors[user_lookup[user]]
        )
        profile = profiles[user]
        rows = []

        for item, score in zip(items, embedding_scores):
            has_content = (
                profile is not None and item in content_lookup
            )
            content_score = (
                float(content_vectors[content_lookup[item]] @ profile)
                if has_content else 0.0
            )
            source = sources.get(item, set())
            values = {
                "embedding_score": float(score),
                "has_user_embedding": 1,
                "positive_users": int(pop_counts[item]),
                "popularity_rank": pop_ranks[item],
                "from_popularity": int("popularity" in source),
                "from_embeddings": int("embeddings" in source),
                "history_items": len(histories[user]),
                "positive_history_items": len(positives[user]),
                "content_score": content_score,
                "has_content_score": int(has_content),
                "from_content": int("content" in source),
            }
            rows.append([values[name] for name in features])

        return np.ascontiguousarray(rows, dtype=np.float64)

    def score_and_select(items, matrix):
        scores = np.asarray(
            ranker.predict(matrix, num_threads=1),
            dtype=np.float64,
        )
        if not np.isfinite(scores).all():
            raise RuntimeError("Non-finite predictions")

        return [
            item for item, score in sorted(
                zip(items, scores),
                key=lambda pair: (-float(pair[1]), pair[0]),
            )[:10]
        ]

    worker = await asyncio.create_subprocess_exec(
        sys.executable, "-u", str(ROOT / "retrieval_worker.py"),
        cwd=str(ROOT),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )

    try:
        stdin, stdout = worker.stdin, worker.stdout
        if stdin is None or stdout is None:
            raise RuntimeError("Worker pipes missing")

        line = await asyncio.wait_for(stdout.readline(), 120)
        if not line or json.loads(line).get("ready") is not True:
            raise RuntimeError("Worker startup failed")

        records = []
        overlaps = []

        for index, user in enumerate(users):
            # One warm-up plus three measured repetitions per user.
            for repetition in range(4):
                start = time.perf_counter()
                stdin.write(
                    (json.dumps({"user_id": user}) + "\n").encode()
                )
                await stdin.drain()
                line = await asyncio.wait_for(stdout.readline(), 30)
                if not line:
                    raise RuntimeError("Worker exited")
                response = json.loads(line)
                if "error" in response:
                    raise RuntimeError(response["error"])

                retrieval_ms = (
                    time.perf_counter() - start
                ) * 1000

                candidates = response["candidates"]
                sources = {
                    row["item_id"]: set(row["sources"])
                    for row in candidates
                }
                candidate_items = sorted(sources)

                # Alternate order to reduce systematic timing bias.
                order = ["candidate", "full"]
                if repetition % 2:
                    order.reverse()

                outputs = {}
                timings = {}
                counts = {}

                for scope in order:
                    start = time.perf_counter()
                    items = (
                        candidate_items
                        if scope == "candidate"
                        else sorted(
                            set(item_ids) - histories[user]
                        )
                    )
                    matrix = build_matrix(user, items, sources)

                    # Check reconstructed features against serving values.
                    if scope == "candidate" and repetition == 0:
                        lookup = {
                            row["item_id"]: row["features"]
                            for row in candidates
                        }
                        expected = np.asarray([
                            [lookup[item][name] for name in features]
                            for item in items
                        ], dtype=np.float64)
                        np.testing.assert_allclose(
                            matrix, expected, rtol=1e-5, atol=1e-6
                        )

                    outputs[scope] = score_and_select(items, matrix)
                    timings[scope] = (
                        time.perf_counter() - start
                    ) * 1000
                    counts[scope] = len(items)

                if repetition:
                    overlaps.append(
                        len(set(outputs["candidate"]) & set(outputs["full"]))
                        / 10
                    )
                    for scope in ["candidate", "full"]:
                        records.append({
                            "scope": scope,
                            "rows_scored": counts[scope],
                            "retrieval_ms": retrieval_ms,
                            "ranking_path_ms": timings[scope],
                            "combined_ms": retrieval_ms + timings[scope],
                        })

            print(f"Benchmarked {index + 1}/{len(users)} users", flush=True)

        frame = pd.DataFrame(records)
        results = {}

        for scope, group in frame.groupby("scope"):
            results[scope] = {
                "measurements": len(group),
                "mean_rows_scored": float(group["rows_scored"].mean()),
                "median_combined_ms": float(group["combined_ms"].median()),
                "p95_combined_ms": float(group["combined_ms"].quantile(0.95)),
                "median_ranking_path_ms": float(
                    group["ranking_path_ms"].median()
                ),
            }

        report = {
            "benchmark": "Candidate reranking versus full unseen catalog",
            "platform": platform.platform(),
            "python": platform.python_version(),
            "catalog_items": len(item_ids),
            "sample": "First 20 sorted learned user IDs; warm users only",
            "repetitions_per_user": 3,
            "top_k": 10,
            "concurrency": 1,
            "ranker_threads": 1,
            "includes": (
                "Retrieval worker round trip, feature construction, "
                "prediction, and top-10 sorting"
            ),
            "excludes": "HTTP, model loading, and startup",
            "comparison_policy": (
                "Both paths use identical model features and pay the "
                "same measured retrieval cost for source indicators"
            ),
            "limitation": (
                "Full-catalog scoring includes items outside the ranker's "
                "candidate-training distribution. Overlap is not relevance "
                "quality. This is a current-catalog workload benchmark."
            ),
            "results": results,
            "median_combined_speedup": (
                results["full"]["median_combined_ms"]
                / results["candidate"]["median_combined_ms"]
            ),
            "mean_top10_overlap_fraction": float(np.mean(overlaps)),
        }

        output = ROOT / "reports/ranking_scope_benchmark.json"
        output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        print(f"\nSaved: {output}")

    finally:
        if worker.returncode is None:
            try:
                worker.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(worker.wait(), 5)
            except asyncio.TimeoutError:
                worker.kill()
                await worker.wait()


if __name__ == "__main__":
    asyncio.run(main())