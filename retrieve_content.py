from pathlib import Path
import json

import faiss
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

TOP_K = 50


def main() -> None:
    faiss.omp_set_num_threads(1)
    REPORTS.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(DATA / "train.parquet")
    train["user_id"] = train["user_id"].astype(str)
    train["item_id"] = train["item_id"].astype(str)

    mappings = json.loads(
        (MODELS / "content_ids.json").read_text(encoding="utf-8")
    )
    item_ids = mappings["item_ids"]
    vectors = np.ascontiguousarray(
        np.load(MODELS / "content_vectors.npy"),
        dtype=np.float32,
    )

    if vectors.ndim != 2 or len(vectors) != len(item_ids):
        raise ValueError("Content vectors and IDs do not match")
    if len(item_ids) != len(set(item_ids)):
        raise ValueError("Duplicate content item IDs")
    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite content vectors")
    if not np.allclose(
        np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5
    ):
        raise ValueError("Content vectors must have unit length")

    item_lookup = {
        item_id: i for i, item_id in enumerate(item_ids)
    }
    training_items = set(train["item_id"])

    histories = {
        str(user_id): set(group["item_id"].tolist())
        for user_id, group in train.groupby("user_id", sort=False)
    }

    positive_pairs = train.loc[
        train["positive"], ["user_id", "item_id"]
    ].drop_duplicates()

    print("Building profiles from positive training history...")

    profiles = {}
    for user_id, group in positive_pairs.groupby(
        "user_id", sort=False
    ):
        positions = [
            item_lookup[item_id]
            for item_id in group["item_id"]
            if item_id in item_lookup
        ]
        if not positions:
            continue

        profile = vectors[positions].mean(axis=0)
        length = float(np.linalg.norm(profile))
        if length > 1e-8:
            profiles[str(user_id)] = np.ascontiguousarray(
                profile / length, dtype=np.float32
            )

    catalogs = {
        "training_catalog": [
            item_id for item_id in item_ids
            if item_id in training_items
        ],
        "expanded_snapshot": item_ids,
    }

    summaries = {}

    for scenario, catalog_ids in catalogs.items():
        positions = [item_lookup[item_id] for item_id in catalog_ids]
        catalog_vectors = np.ascontiguousarray(vectors[positions])

        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(catalog_vectors)

        catalog_set = set(catalog_ids)
        summaries[scenario] = {
            "catalog_items": len(catalog_ids),
            "items_absent_from_training": len(
                catalog_set - training_items
            ),
            "splits": {},
        }

        for split_name in ["rerank", "validation"]:
            # Read only user IDs, not evaluation ratings or targets.
            split_users = pd.read_parquet(
                DATA / f"{split_name}.parquet",
                columns=["user_id"],
            )
            user_ids = sorted(
                split_users["user_id"].astype(str).unique().tolist()
            )

            output = {}
            no_profile = 0

            for user_id in user_ids:
                if user_id not in profiles:
                    no_profile += 1
                    continue

                seen = histories.get(user_id, set())
                seen_in_catalog = len(seen & catalog_set)

                search_k = min(
                    len(catalog_ids), TOP_K + seen_in_catalog
                )
                query = profiles[user_id].reshape(1, -1)
                scores, neighbors = index.search(query, search_k)

                candidates = []
                for position, score in zip(neighbors[0], scores[0]):
                    if position < 0:
                        continue

                    item_id = catalog_ids[int(position)]
                    if item_id in seen:
                        continue

                    candidates.append(
                        {
                            "item_id": item_id,
                            "content_score": float(score),
                        }
                    )
                    if len(candidates) == TOP_K:
                        break

                expected = min(
                    TOP_K, len(catalog_ids) - seen_in_catalog
                )
                if len(candidates) != expected:
                    raise ValueError("Unexpected candidate count")

                output[user_id] = candidates

            destination = (
                DATA / f"{split_name}_content_{scenario}.json"
            )
            destination.write_text(
                json.dumps(output, allow_nan=False),
                encoding="utf-8",
            )

            summaries[scenario]["splits"][split_name] = {
                "users": len(user_ids),
                "users_with_content_candidates": len(output),
                "users_without_content_profile": no_profile,
                "output": destination.name,
            }

            print(f"Saved {destination.name}", flush=True)

    report = {
        "retrieval": "FAISS exact cosine search",
        "profile": (
            "Normalized mean of distinct positively reviewed "
            "training-item content vectors"
        ),
        "candidates_per_user": TOP_K,
        "history": "Training split only; previously reviewed items excluded",
        "no_profile_policy": (
            "No content candidates; popularity fallback remains available"
        ),
        "expanded_snapshot_assumption": (
            "All metadata products assumed available at the cutoff. "
            "This is an exploratory scenario, not verified launch-time "
            "cold-item evaluation."
        ),
        "scenarios": summaries,
        "validation_scored": False,
        "test_scored": False,
    }

    (REPORTS / "content_retrieval_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\nCONTENT RETRIEVAL SUMMARY")
    print(json.dumps(report, indent=2))
    print("\nNo evaluation ratings or targets were used.")
    print("LightGBM was not imported.")


if __name__ == "__main__":
    main()