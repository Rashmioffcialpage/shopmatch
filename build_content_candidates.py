from pathlib import Path
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("Loading existing rerank candidates...")
    existing = pd.read_parquet(DATA / "rerank_candidates.parquet")
    train = pd.read_parquet(DATA / "train.parquet")
    rerank = pd.read_parquet(DATA / "rerank.parquet")

    for frame in [existing, train, rerank]:
        frame["user_id"] = frame["user_id"].astype(str)
        frame["item_id"] = frame["item_id"].astype(str)

    if not train["date"].max() < rerank["date"].min():
        raise ValueError("Training and rerank dates overlap")
    if existing.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Duplicate existing candidates")

    content_candidates = load_json(
        DATA / "rerank_content_training_catalog.json"
    )
    retrieval_ids = load_json(MODELS / "retrieval_ids.json")
    content_ids = load_json(MODELS / "content_ids.json")["item_ids"]

    item_lookup = {
        item_id: i
        for i, item_id in enumerate(retrieval_ids["item_ids"])
    }
    user_lookup = {
        user_id: i
        for i, user_id in enumerate(retrieval_ids["user_ids"])
    }
    content_lookup = {
        item_id: i for i, item_id in enumerate(content_ids)
    }

    user_vectors = np.load(MODELS / "user_vectors.npy")
    item_vectors = np.load(MODELS / "item_vectors.npy")
    content_vectors = np.load(MODELS / "content_vectors.npy")

    catalog = set(train["item_id"])
    if catalog != set(item_lookup):
        raise ValueError("Retrieval catalog mismatch")

    popularity = pd.read_parquet(DATA / "popularity.parquet")
    popularity = popularity.sort_values(
        ["positive_users", "item_id"],
        ascending=[False, True],
        kind="stable",
    )
    pop_counts = dict(
        zip(popularity["item_id"], popularity["positive_users"])
    )
    pop_ranks = {
        item_id: i
        for i, item_id in enumerate(popularity["item_id"], start=1)
    }

    histories = {
        str(user_id): set(group["item_id"])
        for user_id, group in train.groupby("user_id", sort=False)
    }
    positives = {
        str(user_id): set(group["item_id"])
        for user_id, group in train.loc[train["positive"]].groupby(
            "user_id", sort=False
        )
    }
    targets = {
        str(user_id): set(group["item_id"])
        for user_id, group in rerank.loc[rerank["positive"]].groupby(
            "user_id", sort=False
        )
    }

    output = DATA / "rerank_content_candidates.parquet"
    temporary = output.with_suffix(".parquet.part")
    writer = None
    buffer = []
    user_count = 0
    row_count = 0
    positive_count = 0
    recalls = []

    def flush() -> None:
        nonlocal writer
        if not buffer:
            return
        table = pa.Table.from_pylist(buffer)
        if writer is None:
            writer = pq.ParquetWriter(
                temporary, table.schema, compression="snappy"
            )
        writer.write_table(table)
        buffer.clear()

    try:
        for user_id, group in existing.groupby("user_id", sort=True):
            user_id = str(user_id)
            seen = histories.get(user_id, set())
            positive_history = positives.get(user_id, set())
            relevant = targets.get(user_id, set()) - seen

            if not relevant:
                raise ValueError("Unexpected ineligible training user")

            content_items = {
                record["item_id"]
                for record in content_candidates.get(user_id, [])
            }
            candidates = sorted(set(group["item_id"]) | content_items)

            if not set(candidates).issubset(catalog):
                raise ValueError("Candidate outside training catalog")
            if set(candidates) & seen:
                raise ValueError("Seen item in candidate pool")

            pop_items = set(
                group.loc[group["from_popularity"].eq(1), "item_id"]
            )
            embedding_items = set(
                group.loc[group["from_embeddings"].eq(1), "item_id"]
            )

            positions = [
                content_lookup[item_id]
                for item_id in sorted(positive_history)
                if item_id in content_lookup
            ]
            profile = None
            if positions:
                vector = content_vectors[positions].mean(axis=0)
                length = float(np.linalg.norm(vector))
                if length > 1e-8:
                    profile = vector / length

            learned_user = user_id in user_lookup
            embedding_scores = {}
            if learned_user:
                scores = (
                    item_vectors[[item_lookup[item] for item in candidates]]
                    @ user_vectors[user_lookup[user_id]]
                )
                embedding_scores = dict(zip(candidates, scores))

            for item_id in candidates:
                has_content = (
                    profile is not None and item_id in content_lookup
                )
                content_score = 0.0
                if has_content:
                    content_score = float(
                        content_vectors[content_lookup[item_id]] @ profile
                    )

                label = int(item_id in relevant)
                positive_count += label

                buffer.append(
                    {
                        "user_id": user_id,
                        "item_id": item_id,
                        "label": label,
                        "embedding_score": float(
                            embedding_scores.get(item_id, 0.0)
                        ),
                        "has_user_embedding": int(learned_user),
                        "positive_users": int(pop_counts[item_id]),
                        "popularity_rank": int(pop_ranks[item_id]),
                        "from_popularity": int(item_id in pop_items),
                        "from_embeddings": int(item_id in embedding_items),
                        "history_items": len(seen),
                        "positive_history_items": len(positive_history),
                        "content_score": content_score,
                        "has_content_score": int(has_content),
                        "from_content": int(item_id in content_items),
                    }
                )

            recalls.append(
                len(set(candidates) & relevant) / len(relevant)
            )
            row_count += len(candidates)
            user_count += 1

            if user_count % 500 == 0:
                flush()
            if user_count % 5000 == 0:
                print(f"Processed {user_count:,} users...", flush=True)

        flush()
    finally:
        if writer is not None:
            writer.close()

    if user_count == 0:
        raise ValueError("No candidate users")

    temporary.replace(output)

    summary = {
        "split": "rerank",
        "catalog": "Training-observed items only",
        "users": user_count,
        "candidate_rows": row_count,
        "positive_candidate_rows": positive_count,
        "mean_candidates_per_user": row_count / user_count,
        "candidate_recall_macro": float(np.mean(recalls)),
        "new_features": [
            "content_score",
            "has_content_score",
            "from_content",
        ],
        "content_score_policy": (
            "Cosine score for every representable candidate, "
            "not only candidates returned by content search"
        ),
        "positive_target_injection": False,
        "validation_scored": False,
        "test_scored": False,
    }

    (REPORTS / "content_ranker_candidates_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nCONTENT RANKER CANDIDATES")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {output}")
    print("Neither FAISS nor LightGBM was imported.")


if __name__ == "__main__":
    main()