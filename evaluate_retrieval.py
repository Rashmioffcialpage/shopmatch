from pathlib import Path
import json
import math

import faiss
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

K = 50


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    faiss.omp_set_num_threads(2)

    train = pd.read_parquet(PROCESSED / "train.parquet")
    evaluation = pd.read_parquet(PROCESSED / "rerank.parquet")
    baseline = pd.read_csv(
        REPORTS / "baseline_rerank_users.csv",
        dtype={"user_id": str},
    )
    popularity = pd.read_parquet(PROCESSED / "popularity.parquet")

    if not train["date"].max() < evaluation["date"].min():
        raise ValueError("Training and evaluation dates overlap")

    mappings = json.loads(
        (MODELS / "retrieval_ids.json").read_text(encoding="utf-8")
    )
    user_ids = mappings["user_ids"]
    item_ids = mappings["item_ids"]

    user_lookup = {
        user_id: index for index, user_id in enumerate(user_ids)
    }
    catalog = set(item_ids)

    user_vectors = np.ascontiguousarray(
        np.load(MODELS / "user_vectors.npy"), dtype=np.float32
    )
    item_vectors = np.ascontiguousarray(
        np.load(MODELS / "item_vectors.npy"), dtype=np.float32
    )

    if user_vectors.shape[0] != len(user_ids):
        raise ValueError("User mapping and vectors do not match")
    if item_vectors.shape[0] != len(item_ids):
        raise ValueError("Item mapping and vectors do not match")
    if user_vectors.shape[1] != item_vectors.shape[1]:
        raise ValueError("Embedding dimensions do not match")
    if not (
        np.isfinite(user_vectors).all()
        and np.isfinite(item_vectors).all()
    ):
        raise ValueError("Non-finite embeddings")
    if catalog != set(train["item_id"]):
        raise ValueError("Model catalog differs from training catalog")
    if set(popularity["item_id"]) != catalog:
        raise ValueError("Popularity catalog differs from model catalog")

    # Exact inner-product search: a correctness reference.
    index = faiss.IndexFlatIP(item_vectors.shape[1])
    index.add(item_vectors)
    faiss.write_index(index, str(MODELS / "items_flat.faiss"))

    histories = {
        str(user_id): set(group["item_id"].tolist())
        for user_id, group in train.groupby("user_id", sort=False)
    }
    ranked_popularity = popularity["item_id"].tolist()

    positives = evaluation.loc[
        evaluation["positive"], ["user_id", "item_id"]
    ].drop_duplicates()

    rows = []

    print("Evaluating retrieval on the rerank split...")

    for user_id, group in positives.groupby("user_id", sort=True):
        user_id = str(user_id)
        seen = histories.get(user_id, set())
        relevant = set(group["item_id"].tolist()) - seen

        if not relevant:
            continue

        if user_id in user_lookup:
            query = user_vectors[
                user_lookup[user_id]:user_lookup[user_id] + 1
            ]

            # Fetch enough results to remove all previously seen items
            # while still returning up to 50 eligible products.
            search_k = min(len(item_ids), K + len(seen))
            _, neighbors = index.search(query, search_k)

            recommendations = [
                item_ids[int(item_index)]
                for item_index in neighbors[0]
                if item_index >= 0
                and item_ids[int(item_index)] not in seen
            ][:K]
            route = "embedding_retrieval"
        else:
            recommendations = []
            for item_id in ranked_popularity:
                if item_id not in seen:
                    recommendations.append(item_id)
                    if len(recommendations) == K:
                        break
            route = "popularity_fallback"

        if len(recommendations) != len(set(recommendations)):
            raise ValueError("Duplicate recommendations")
        if set(recommendations) & seen:
            raise ValueError("Previously reviewed item recommended")

        recall = len(set(recommendations) & relevant) / len(relevant)

        dcg = sum(
            1.0 / math.log2(rank + 2)
            for rank, item_id in enumerate(recommendations[:10])
            if item_id in relevant
        )
        ideal_dcg = sum(
            1.0 / math.log2(rank + 2)
            for rank in range(min(10, len(relevant)))
        )

        rows.append(
            {
                "user_id": user_id,
                "cohort": (
                    "warm_user" if user_id in histories else "cold_user"
                ),
                "route": route,
                "relevant_items": len(relevant),
                "recall_at_50": recall,
                "ndcg_at_10": dcg / ideal_dcg,
            }
        )

    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("No eligible evaluation users")

    # Compare exactly the same users and target counts.
    compared = results.merge(
        baseline,
        on="user_id",
        how="outer",
        suffixes=("_retrieval", "_baseline"),
        indicator=True,
        validate="one_to_one",
    )
    if not compared["_merge"].eq("both").all():
        raise ValueError("Baseline and retrieval user sets differ")
    if not compared["relevant_items_retrieval"].eq(
        compared["relevant_items_baseline"]
    ).all():
        raise ValueError("Baseline and retrieval targets differ")
    if not compared["cohort_retrieval"].eq(
        compared["cohort_baseline"]
    ).all():
        raise ValueError("Baseline and retrieval cohorts differ")

    metrics = results[["recall_at_50", "ndcg_at_10"]].to_numpy()
    if not np.isfinite(metrics).all():
        raise ValueError("Non-finite metrics")
    if not ((metrics >= 0) & (metrics <= 1)).all():
        raise ValueError("Metrics outside [0, 1]")

    comparisons = {}
    for cohort in ["overall", "warm_user", "cold_user"]:
        subset = compared
        if cohort != "overall":
            subset = compared.loc[
                compared["cohort_retrieval"] == cohort
            ]

        if subset.empty:
            comparisons[cohort] = {"users": 0}
            continue

        comparisons[cohort] = {
            "users": len(subset),
            "baseline_recall_at_50": float(
                subset["recall_at_50_baseline"].mean()
            ),
            "retrieval_recall_at_50": float(
                subset["recall_at_50_retrieval"].mean()
            ),
            "baseline_ndcg_at_10": float(
                subset["ndcg_at_10_baseline"].mean()
            ),
            "retrieval_ndcg_at_10": float(
                subset["ndcg_at_10_retrieval"].mean()
            ),
        }

    summary = {
        "model": "BPR embeddings with popularity fallback",
        "evaluation_split": "rerank",
        "index": "FAISS IndexFlatIP: exact inner-product search",
        "catalog_items": len(item_ids),
        "unavailable_targets": "Retained as misses",
        "history": "Frozen at training cutoff",
        "route_counts": {
            str(route): int(count)
            for route, count in results["route"].value_counts().items()
        },
        "comparison": comparisons,
        "validation_evaluated": False,
        "test_evaluated": False,
    }

    results.to_csv(
        REPORTS / "retrieval_rerank_users.csv", index=False
    )
    (REPORTS / "retrieval_rerank_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nRETRIEVAL RESULTS")
    print(json.dumps(summary, indent=2))
    print("\nSaved FAISS index and evaluation reports.")
    print("Validation and test outcomes were not scored.")


if __name__ == "__main__":
    main()