from pathlib import Path
import json

import faiss
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

CANDIDATES_PER_SOURCE = 50


def main() -> None:
    faiss.omp_set_num_threads(2)

    train = pd.read_parquet(PROCESSED / "train.parquet")
    rerank = pd.read_parquet(PROCESSED / "rerank.parquet")
    popularity = pd.read_parquet(PROCESSED / "popularity.parquet")

    if not train["date"].max() < rerank["date"].min():
        raise ValueError("Training and rerank dates overlap")

    mappings = json.loads(
        (MODELS / "retrieval_ids.json").read_text(encoding="utf-8")
    )
    item_ids = mappings["item_ids"]
    user_ids = mappings["user_ids"]

    item_lookup = {
        item_id: index for index, item_id in enumerate(item_ids)
    }
    user_lookup = {
        user_id: index for index, user_id in enumerate(user_ids)
    }

    user_vectors = np.ascontiguousarray(
        np.load(MODELS / "user_vectors.npy"), dtype=np.float32
    )
    item_vectors = np.ascontiguousarray(
        np.load(MODELS / "item_vectors.npy"), dtype=np.float32
    )

    if item_vectors.shape[0] != len(item_ids):
        raise ValueError("Item vectors and mapping differ")
    if user_vectors.shape[0] != len(user_ids):
        raise ValueError("User vectors and mapping differ")
    if set(item_ids) != set(train["item_id"]):
        raise ValueError("Model catalog differs from training catalog")
    if set(popularity["item_id"]) != set(item_ids):
        raise ValueError("Popularity catalog differs from model catalog")

    index = faiss.IndexFlatIP(item_vectors.shape[1])
    index.add(item_vectors)

    histories = {
        str(user_id): set(group["item_id"].tolist())
        for user_id, group in train.groupby("user_id", sort=False)
    }

    positive_history_counts = (
        train.loc[train["positive"], ["user_id", "item_id"]]
        .drop_duplicates()
        .groupby("user_id")
        .size()
        .to_dict()
    )

    popularity = popularity.sort_values(
        ["positive_users", "item_id"],
        ascending=[False, True],
        kind="stable",
    )
    popular_items = popularity["item_id"].tolist()
    popularity_counts = dict(
        zip(popularity["item_id"], popularity["positive_users"])
    )
    popularity_positions = {
        item_id: rank
        for rank, item_id in enumerate(popular_items, start=1)
    }

    # Same eligible-user task as the existing baseline.
    positives = rerank.loc[
        rerank["positive"], ["user_id", "item_id"]
    ].drop_duplicates()

    output = PROCESSED / "rerank_candidates.parquet"
    temporary = output.with_suffix(".parquet.part")

    writer = None
    buffer = []
    users_processed = 0
    candidate_rows = 0
    targets_total = 0
    targets_retrieved = 0
    users_with_hits = 0
    macro_recalls = []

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
        for user_id, group in positives.groupby("user_id", sort=True):
            user_id = str(user_id)
            seen = histories.get(user_id, set())
            relevant = set(group["item_id"].tolist()) - seen

            if not relevant:
                continue

            pop_candidates = []
            for item_id in popular_items:
                if item_id not in seen:
                    pop_candidates.append(item_id)
                    if len(pop_candidates) == CANDIDATES_PER_SOURCE:
                        break

            embedding_candidates = []
            learned_user = user_id in user_lookup

            if learned_user:
                query = user_vectors[
                    user_lookup[user_id]:user_lookup[user_id] + 1
                ]
                search_k = min(
                    len(item_ids),
                    CANDIDATES_PER_SOURCE + len(seen),
                )
                _, neighbors = index.search(query, search_k)

                embedding_candidates = [
                    item_ids[int(item_index)]
                    for item_index in neighbors[0]
                    if item_index >= 0
                    and item_ids[int(item_index)] not in seen
                ][:CANDIDATES_PER_SOURCE]

            # Deduplicate without using evaluation targets.
            candidates = list(
                dict.fromkeys(pop_candidates + embedding_candidates)
            )
            pop_set = set(pop_candidates)
            embedding_set = set(embedding_candidates)

            if set(candidates) & seen:
                raise ValueError("Seen item included in candidates")

            embedding_scores = {}
            if learned_user:
                candidate_indices = [
                    item_lookup[item_id] for item_id in candidates
                ]
                scores = (
                    item_vectors[candidate_indices]
                    @ user_vectors[user_lookup[user_id]]
                )
                embedding_scores = dict(zip(candidates, scores))

            hit_count = len(set(candidates) & relevant)
            targets_total += len(relevant)
            targets_retrieved += hit_count
            users_with_hits += int(hit_count > 0)
            macro_recalls.append(hit_count / len(relevant))

            for item_id in candidates:
                buffer.append(
                    {
                        "user_id": user_id,
                        "item_id": item_id,
                        "label": int(item_id in relevant),
                        "embedding_score": float(
                            embedding_scores.get(item_id, 0.0)
                        ),
                        "has_user_embedding": int(learned_user),
                        "positive_users": int(
                            popularity_counts[item_id]
                        ),
                        "popularity_rank": int(
                            popularity_positions[item_id]
                        ),
                        "from_popularity": int(item_id in pop_set),
                        "from_embeddings": int(
                            item_id in embedding_set
                        ),
                        "history_items": len(seen),
                        "positive_history_items": int(
                            positive_history_counts.get(user_id, 0)
                        ),
                    }
                )

            users_processed += 1
            candidate_rows += len(candidates)

            if users_processed % 500 == 0:
                flush()

            if users_processed % 5000 == 0:
                print(f"Processed {users_processed:,} users...")

        flush()
    finally:
        if writer is not None:
            writer.close()

    if users_processed == 0:
        raise ValueError("No eligible users")

    temporary.replace(output)

    summary = {
        "split": "rerank",
        "users": users_processed,
        "candidate_rows": candidate_rows,
        "candidates_per_source": CANDIDATES_PER_SOURCE,
        "maximum_candidates_per_user": 100,
        "mean_candidates_per_user": candidate_rows / users_processed,
        "relevant_targets": targets_total,
        "retrieved_targets": targets_retrieved,
        "candidate_recall_macro": float(np.mean(macro_recalls)),
        "users_with_at_least_one_retrieved_target": users_with_hits,
        "features_use": "Training interactions and trained embeddings only",
        "labels_use": "Positive novel-item feedback in rerank split",
        "positive_target_injection": False,
        "label_zero_meaning": (
            "No observed positive target in this window; "
            "not a confirmed dislike"
        ),
        "cold_item_support": False,
        "validation_evaluated": False,
        "test_evaluated": False,
    }

    (REPORTS / "candidate_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nCANDIDATE SUMMARY")
    print(json.dumps(summary, indent=2))
    print("\nSaved data/processed/rerank_candidates.parquet")


if __name__ == "__main__":
    main()