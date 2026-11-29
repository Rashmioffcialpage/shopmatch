from pathlib import Path
import asyncio
import json
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent


async def main() -> None:
    candidates = pd.read_parquet(
        ROOT / "data/processed/rerank_content_candidates.parquet"
    )

    config = json.loads(
        (ROOT / "models/content_ranker_config.json").read_text(
            encoding="utf-8"
        )
    )
    features = config["features"]

    # Exercise different serving paths using deterministic samples.
    groups = candidates.groupby("user_id", sort=True)
    user_flags = groups[
        ["has_user_embedding", "has_content_score"]
    ].max()

    cohorts = {
        "no_embedding_or_content": user_flags.loc[
            user_flags["has_user_embedding"].eq(0)
            & user_flags["has_content_score"].eq(0)
        ],
        "embedding_available": user_flags.loc[
            user_flags["has_user_embedding"].eq(1)
        ],
        "content_available": user_flags.loc[
            user_flags["has_content_score"].eq(1)
        ],
    }

    selected = set()
    for name, frame in cohorts.items():
        users = frame.head(10).index.tolist()
        selected.update(users)
        print(f"{name}: selected {len(users)} users")

    if not selected:
        raise RuntimeError("No users selected")

    worker = await asyncio.create_subprocess_exec(
        sys.executable,
        "-u",
        str(ROOT / "retrieval_worker.py"),
        cwd=str(ROOT),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )

    try:
        stdin = worker.stdin
        stdout = worker.stdout
        if stdin is None or stdout is None:
            raise RuntimeError("Worker pipes unavailable")

        startup_line = await asyncio.wait_for(
            stdout.readline(), timeout=120
        )
        if not startup_line:
            raise RuntimeError("Worker exited during startup")

        startup = json.loads(startup_line)
        if startup.get("ready") is not True:
            raise RuntimeError(f"Worker not ready: {startup}")

        checked_rows = 0

        for user_id in sorted(selected):
            stdin.write(
                (
                    json.dumps({"user_id": str(user_id)}) + "\n"
                ).encode("utf-8")
            )
            await stdin.drain()

            line = await asyncio.wait_for(
                stdout.readline(), timeout=30
            )
            if not line:
                raise RuntimeError("Worker exited")

            result = json.loads(line)
            if "error" in result:
                raise RuntimeError(result["error"])

            rows = result["candidates"]
            online_ids = [row["item_id"] for row in rows]

            if len(online_ids) != len(set(online_ids)):
                raise RuntimeError(
                    f"Duplicate worker candidates for {user_id}"
                )

            offline = groups.get_group(user_id).set_index("item_id")
            online = {
                row["item_id"]: row["features"] for row in rows
            }

            if set(offline.index) != set(online):
                raise RuntimeError(
                    f"Candidate pool mismatch for {user_id}: "
                    f"offline-only={len(set(offline.index) - set(online))}, "
                    f"online-only={len(set(online) - set(offline.index))}"
                )

            item_ids = sorted(online)
            expected = offline.loc[
                item_ids, features
            ].to_numpy(dtype=np.float64)

            actual = np.asarray(
                [
                    [online[item][name] for name in features]
                    for item in item_ids
                ],
                dtype=np.float64,
            )

            if not np.isfinite(actual).all():
                raise RuntimeError("Non-finite worker features")

            matches = np.isclose(
                expected, actual, rtol=1e-5, atol=1e-6
            )
            if not matches.all():
                row_index, column_index = np.argwhere(~matches)[0]
                raise RuntimeError(
                    f"Feature mismatch: user={user_id}, "
                    f"item={item_ids[row_index]}, "
                    f"feature={features[column_index]}, "
                    f"offline={expected[row_index, column_index]}, "
                    f"online={actual[row_index, column_index]}"
                )

            checked_rows += len(item_ids)
            print(
                f"PASS — {user_id}: "
                f"{len(item_ids)} candidate rows match"
            )

        print(
            f"\nPASS — candidate pools and all {len(features)} "
            f"features match for {len(selected)} sampled users "
            f"and {checked_rows:,} candidate rows."
        )
        print("This is a sampled parity check, not an exhaustive one.")

    finally:
        if worker.returncode is None:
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


if __name__ == "__main__":
    asyncio.run(main())