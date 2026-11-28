from pathlib import Path
import json
import math

import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def ranking_metrics(
    recommendations: list[str],
    relevant: set[str],
) -> tuple[float, float]:
    recall = len(set(recommendations[:50]) & relevant) / len(relevant)

    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, item_id in enumerate(recommendations[:10])
        if item_id in relevant
    )
    ideal = sum(
        1.0 / math.log2(rank + 2)
        for rank in range(min(10, len(relevant)))
    )

    return recall, dcg / ideal


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)

    candidate_path = DATA / "validation_faiss_candidates.json"
    if not candidate_path.is_file():
        raise FileNotFoundError(
            "Missing validation candidates. "
            "Run python retrieve_validation.py first."
        )

    print("Reading validation data...", flush=True)

    train = pd.read_parquet(DATA / "train.parquet")
    validation = pd.read_parquet(DATA / "validation.parquet")
    rerank_dates = pd.read_parquet(
        DATA / "rerank.parquet", columns=["date"]
    )

    for frame in [train, validation]:
        frame["user_id"] = frame["user_id"].astype(str)
        frame["item_id"] = frame["item_id"].astype(str)

    if not (
        train["date"].max()
        < rerank_dates["date"].min()
        <= rerank_dates["date"].max()
        < validation["date"].min()
    ):
        raise ValueError("Chronological split order is invalid")

    mappings = json.loads(
        (MODELS / "retrieval_ids.json").read_text(encoding="utf-8")
    )
    config = json.loads(
        (MODELS / "ranker_config.json").read_text(encoding="utf-8")
    )
    saved_candidates = json.loads(
        candidate_path.read_text(encoding="utf-8")
    )

    item_ids = mappings["item_ids"]
    user_ids = mappings["user_ids"]

    item_lookup = {
        item_id: index for index, item_id in enumerate(item_ids)
    }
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

    if user_vectors.ndim != 2 or item_vectors.ndim != 2:
        raise ValueError("Embeddings must be two-dimensional")
    if user_vectors.shape[0] != len(user_ids):
        raise ValueError("User mapping mismatch")
    if item_vectors.shape[0] != len(item_ids):
        raise ValueError("Item mapping mismatch")
    if user_vectors.shape[1] != item_vectors.shape[1]:
        raise ValueError("Embedding dimension mismatch")
    if not (
        np.isfinite(user_vectors).all()
        and np.isfinite(item_vectors).all()
    ):
        raise ValueError("Invalid embeddings")
    if catalog != set(train["item_id"]):
        raise ValueError("Training catalog mismatch")

    print("Loading LightGBM ranker...", flush=True)

    ranker = lgb.Booster(
    model_file=str(MODELS / "ranker.txt")
)
    features = config["features"]

    if ranker.feature_name() != features:
        raise ValueError("Ranker feature order mismatch")

    popularity = pd.read_parquet(DATA / "popularity.parquet")
    popularity["item_id"] = popularity["item_id"].astype(str)

    if popularity["item_id"].duplicated().any():
        raise ValueError("Duplicate products in popularity ranking")

    popularity = popularity.sort_values(
        ["positive_users", "item_id"],
        ascending=[False, True],
        kind="stable",
    )

    if set(popularity["item_id"]) != catalog:
        raise ValueError("Popularity catalog mismatch")

    popular_items = popularity["item_id"].tolist()
    pop_counts = dict(
        zip(popularity["item_id"], popularity["positive_users"])
    )
    pop_positions = {
        item_id: rank
        for rank, item_id in enumerate(popular_items, start=1)
    }

    histories: dict[str, set[str]] = {
        str(user_id): set(group["item_id"].tolist())
        for user_id, group in train.groupby("user_id", sort=False)
    }

    positive_counts = (
        train.loc[train["positive"], ["user_id", "item_id"]]
        .drop_duplicates()
        .groupby("user_id")
        .size()
        .to_dict()
    )

    positives = validation.loc[
        validation["positive"], ["user_id", "item_id"]
    ].drop_duplicates()

    records = []
    evaluated_users = 0
    repeat_only_users = 0

    print("Evaluating saved candidates...", flush=True)

    for user_id, group in positives.groupby("user_id", sort=True):
        user_id = str(user_id)
        seen = histories.get(user_id, set())
        relevant = set(group["item_id"].tolist()) - seen

        if not relevant:
            repeat_only_users += 1
            continue

        pop_candidates = []
        for item_id in popular_items:
            if item_id not in seen:
                pop_candidates.append(item_id)
                if len(pop_candidates) == 50:
                    break

        learned_user = user_id in user_lookup
        embedding_candidates: list[str] = []

        if learned_user:
            if user_id not in saved_candidates:
                raise ValueError(
                    f"Missing saved FAISS candidates for {user_id}. "
                    "Run retrieve_validation.py again."
                )

            embedding_candidates = saved_candidates[user_id]

            if not isinstance(embedding_candidates, list):
                raise ValueError("Saved candidates must be a list")
            if not all(
                isinstance(item, str) for item in embedding_candidates
            ):
                raise ValueError("Candidate IDs must be strings")
            if len(embedding_candidates) != min(
                50, len(catalog - seen)
            ):
                raise ValueError("Unexpected saved candidate count")
            if len(embedding_candidates) != len(
                set(embedding_candidates)
            ):
                raise ValueError("Duplicate saved candidates")
            if not set(embedding_candidates).issubset(catalog):
                raise ValueError("Saved candidate outside catalog")
            if set(embedding_candidates) & seen:
                raise ValueError("Saved candidate contains a seen item")

        candidates = list(
            dict.fromkeys(pop_candidates + embedding_candidates)
        )
        if not candidates:
            raise ValueError(f"No candidates for {user_id}")

        pop_set = set(pop_candidates)
        embedding_set = set(embedding_candidates)

        scores_by_item = {}
        if learned_user:
            candidate_indices = [
                item_lookup[item_id] for item_id in candidates
            ]
            embedding_scores = (
                item_vectors[candidate_indices]
                @ user_vectors[user_lookup[user_id]]
            )
            scores_by_item = dict(
                zip(candidates, embedding_scores)
            )

        feature_rows = [
            {
                "embedding_score": float(
                    scores_by_item.get(item_id, 0.0)
                ),
                "has_user_embedding": int(learned_user),
                "positive_users": int(pop_counts[item_id]),
                "popularity_rank": int(pop_positions[item_id]),
                "from_popularity": int(item_id in pop_set),
                "from_embeddings": int(item_id in embedding_set),
                "history_items": len(seen),
                "positive_history_items": int(
                    positive_counts.get(user_id, 0)
                ),
            }
            for item_id in candidates
        ]

        frame = pd.DataFrame(feature_rows)[features]
        feature_values = np.ascontiguousarray(
            frame.to_numpy(dtype=np.float64)
        )

        if not np.isfinite(feature_values).all():
            raise ValueError("Non-finite ranking features")

        scores = np.asarray(
            ranker.predict(feature_values, num_threads=1),
            dtype=np.float64,
        )

        if scores.shape != (len(candidates),):
            raise ValueError("Unexpected ranker prediction shape")
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite ranker predictions")

        reranked = [
            item_id
            for item_id, score in sorted(
                zip(candidates, scores),
                key=lambda pair: (-float(pair[1]), pair[0]),
            )
        ][:50]

        recommendations = {
            "popularity": pop_candidates,
            "retrieval": (
                embedding_candidates
                if learned_user
                else pop_candidates
            ),
            "two_stage": reranked,
        }

        candidate_recall = (
            len(set(candidates) & relevant) / len(relevant)
        )

        for model_name, recommended in recommendations.items():
            if len(recommended) != len(set(recommended)):
                raise ValueError("Duplicate recommendations")
            if set(recommended) & seen:
                raise ValueError("Previously reviewed item recommended")

            recall, ndcg = ranking_metrics(recommended, relevant)

            records.append(
                {
                    "user_id": user_id,
                    "cohort": (
                        "warm_user"
                        if user_id in histories
                        else "cold_user"
                    ),
                    "has_user_embedding": learned_user,
                    "model": model_name,
                    "relevant_items": len(relevant),
                    "recall_at_50": recall,
                    "ndcg_at_10": ndcg,
                    "candidate_recall": candidate_recall,
                }
            )

        evaluated_users += 1

        if evaluated_users % 5000 == 0:
            print(
                f"Evaluated {evaluated_users:,} users...",
                flush=True,
            )

    results = pd.DataFrame(records)
    if results.empty:
        raise ValueError("No eligible validation users")

    if results.duplicated(["user_id", "model"]).any():
        raise ValueError("Duplicate user-model results")

    if not results.groupby("user_id").size().eq(3).all():
        raise ValueError("Each user must have three model results")

    values = results[
        ["recall_at_50", "ndcg_at_10", "candidate_recall"]
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        raise ValueError("Non-finite metrics")
    if not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Metrics outside [0, 1]")

    summaries = {}

    for cohort in ["overall", "warm_user", "cold_user"]:
        subset = results
        if cohort != "overall":
            subset = results.loc[results["cohort"] == cohort]

        summaries[cohort] = {}

        for model_name, group in subset.groupby("model", sort=True):
            summaries[cohort][model_name] = {
                "users": len(group),
                "recall_at_50": float(
                    group["recall_at_50"].mean()
                ),
                "ndcg_at_10": float(
                    group["ndcg_at_10"].mean()
                ),
            }

    summary = {
        "evaluation_split": "validation",
        "evaluation_start": validation["date"].min().isoformat(),
        "evaluation_end": validation["date"].max().isoformat(),
        "eligible_users": evaluated_users,
        "skipped_repeat_only_users": repeat_only_users,
        "users_without_positive_feedback": int(
            validation["user_id"].nunique()
            - positives["user_id"].nunique()
        ),
        "history_policy": "Frozen at training cutoff for all models",
        "cold_user_definition": "User absent from train split",
        "candidate_policy": (
            "50 popularity + 50 embeddings; deduplicated"
        ),
        "retrieval_execution": (
            "FAISS candidates generated in a separate process"
        ),
        "catalog_policy": "Training-observed items only",
        "unavailable_targets": "Retained as misses",
        "candidate_recall_macro": float(
            results.loc[
                results["model"] == "two_stage",
                "candidate_recall",
            ].mean()
        ),
        "metrics": summaries,
        "test_evaluated": False,
    }

    results.to_csv(
        REPORTS / "validation_user_metrics.csv",
        index=False,
    )
    (REPORTS / "validation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nVALIDATION RESULTS")
    print(json.dumps(summary, indent=2))
    print(
        "\nAll eligible users were retained, "
        "including retrieval misses."
    )
    print("Test outcomes were not scored.")


if __name__ == "__main__":
    main()