from pathlib import Path
import json
import time

import httpx
import numpy as np


ROOT = Path(__file__).resolve().parent


def main():
    mappings = json.loads(
        (ROOT / "models/retrieval_ids.json").read_text(
            encoding="utf-8"
        )
    )

    users = {
        "cold_user": ["benchmark-new-user"],
        "warm_users": mappings["user_ids"][:50],
    }
    report = {
        "environment": "Local Docker container",
        "concurrency": 1,
        "requests_per_cohort": 100,
        "top_k": 10,
        "includes": "HTTP round trip, retrieval, and reranking",
        "results": {},
    }

    with httpx.Client(
        base_url="http://127.0.0.1:8000",
        timeout=60,
    ) as client:
        for cohort, user_ids in users.items():
            # Warm up the service before recording timings.
            for user_id in user_ids[:5]:
                response = client.post(
                    "/recommendations",
                    json={"user_id": user_id, "top_k": 10},
                )
                response.raise_for_status()

            timings = []

            for index in range(100):
                user_id = user_ids[index % len(user_ids)]

                started = time.perf_counter()
                response = client.post(
                    "/recommendations",
                    json={"user_id": user_id, "top_k": 10},
                )
                response.raise_for_status()
                elapsed_ms = (
                    time.perf_counter() - started
                ) * 1000

                assert len(response.json()["recommendations"]) == 10
                timings.append(elapsed_ms)

            report["results"][cohort] = {
                "requests": len(timings),
                "median_ms": float(np.median(timings)),
                "p95_ms": float(np.percentile(timings, 95)),
                "maximum_ms": float(np.max(timings)),
            }

    destination = ROOT / "reports/api_latency.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()