from pathlib import Path
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from evaluate_validation import ranking_metrics


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("Loading models and validation data...", flush=True)

    train = pd.read_parquet(DATA / "train.parquet")
    validation = pd.read_parquet(DATA / "validation.parquet")
    popularity = pd.read_parquet(DATA / "popularity.parquet")

    for frame in [train, validation, popularity]:
        frame["item_id"] = frame["item_id"].astype(str)
    for frame in [train, validation]:
        frame["user_id"] = frame["user_id"].astype(str)

    config = read_json(MODELS / "content_ranker_config.json")
    retrieval_ids = read_json(MODELS / "retrieval_ids.json")
    content_ids = read_json(MODELS / "content_ids.json")["item_ids"]

    saved_embeddings = read_json(
        DATA / "validation_faiss_candidates.json"
    )
    saved_content = read_json(
        DATA / "validation_content_training_catalog.json"
    )

    item_lookup = {
        value: i
        for i, value in enumerate(retrieval_ids["item_ids"])
    }
    user_lookup = {
        value: i
        for i, value in enumerate(retrieval_ids["user_ids"])
    }
    content_lookup = {
        value: i for i, value in enumerate(content_ids)
    }

    user_vectors = np.load(MODELS / "user_vectors.npy")
    item_vectors = np.load(MODELS / "item_vectors.npy")
    content_vectors = np.load(MODELS / "content_vectors.npy")

    catalog = set(train["item_id"])
    if catalog != set(item_lookup):
        raise ValueError("Training catalog mismatch")

    ranker = lgb.Booster(
        model_file=str(MODELS / "content_ranker.txt")
    )
    features = config["features"]
    if ranker.feature_name() != features:
        raise ValueError("Model feature order mismatch")

    popularity = popularity.sort_values(
        ["positive_users", "item_id"],
        ascending=[False, True],
        kind="stable",
    )
    popular_items = popularity["item_id"].tolist()
    pop_counts = dict(
        zip(popularity["item_id"], popularity["positive_users"])
    )
    pop_ranks = {
        item_id: i
        for i, item_id in enumerate(popular_items, start=1)
    }

    histories = {
        str(user_id): set(group["item_id"])
        for user_id, group in train.groupby("user_id", sort=False)
    }
    positive_histories = {
        str(user_id): set(group["item_id"])
        for user_id, group in train.loc[train["positive"]].groupby(
            "user_id", sort=False
        )
    }

    positives = validation.loc[
        validation["positive"], ["user_id", "item_id"]
    ].drop_duplicates()

    rows = []

    for user_id, group in positives.groupby("user_id", sort=True):
        user_id = str(user_id)
        seen = histories.get(user_id, set())
        positive_history = positive_histories.get(user_id, set())
        relevant = set(group["item_id"]) - seen

        if not relevant:
            continue

        pop_candidates = []
        for item_id in popular_items:
            if item_id not in seen:
                pop_candidates.append(item_id)
                if len(pop_candidates) == 50:
                    break

        learned_user = user_id in user_lookup
        if learned_user and user_id not in saved_embeddings:
            raise ValueError(f"Missing embedding candidates: {user_id}")

        embedding_candidates = saved_embeddings.get(user_id, [])
        content_candidates = [
            record["item_id"]
            for record in saved_content.get(user_id, [])
        ]

        candidates = sorted(
            set(pop_candidates)
            | set(embedding_candidates)
            | set(content_candidates)
        )

        if not candidates:
            raise ValueError("Empty candidate pool")
        if not set(candidates).issubset(catalog):
            raise ValueError("Candidate outside training catalog")
        if set(candidates) & seen:
            raise ValueError("Previously reviewed candidate")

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

        if profile is not None and user_id not in saved_content:
            raise ValueError(f"Missing content candidates: {user_id}")

        embedding_scores = {}
        if learned_user:
            scores = (
                item_vectors[[item_lookup[item] for item in candidates]]
                @ user_vectors[user_lookup[user_id]]
            )
            embedding_scores = dict(zip(candidates, scores))

        pop_set = set(pop_candidates)
        embedding_set = set(embedding_candidates)
        content_set = set(content_candidates)

        feature_rows = []
        for item_id in candidates:
            has_content = (
                profile is not None and item_id in content_lookup
            )
            content_score = 0.0
            if has_content:
                content_score = float(
                    content_vectors[content_lookup[item_id]] @ profile
                )

            feature_rows.append(
                {
                    "embedding_score": float(
                        embedding_scores.get(item_id, 0.0)
                    ),
                    "has_user_embedding": int(learned_user),
                    "positive_users": int(pop_counts[item_id]),
                    "popularity_rank": int(pop_ranks[item_id]),
                    "from_popularity": int(item_id in pop_set),
                    "from_embeddings": int(item_id in embedding_set),
                    "history_items": len(seen),
                    "positive_history_items": len(positive_history),
                    "content_score": content_score,
                    "has_content_score": int(has_content),
                    "from_content": int(item_id in content_set),
                }
            )

        matrix = np.ascontiguousarray(
            pd.DataFrame(feature_rows)[features].to_numpy(
                dtype=np.float64
            )
        )
        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite features")

        scores = np.asarray(
            ranker.predict(matrix, num_threads=1),
            dtype=np.float64,
        )
        if scores.shape != (len(candidates),):
            raise ValueError("Unexpected prediction shape")
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite predictions")

        recommendations = [
            item_id
            for item_id, score in sorted(
                zip(candidates, scores),
                key=lambda pair: (-float(pair[1]), pair[0]),
            )
        ][:50]

        recall, ndcg = ranking_metrics(recommendations, relevant)

        rows.append(
            {
                "user_id": user_id,
                "cohort": (
                    "warm_user" if user_id in histories else "cold_user"
                ),
                "model": "content_two_stage",
                "relevant_items": len(relevant),
                "recall_at_50": recall,
                "ndcg_at_10": ndcg,
                "candidate_recall": (
                    len(set(candidates) & relevant) / len(relevant)
                ),
            }
        )

        if len(rows) % 5000 == 0:
            print(f"Evaluated {len(rows):,} users...", flush=True)

    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("No eligible validation users")

    values = results[
        ["recall_at_50", "ndcg_at_10", "candidate_recall"]
    ].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite metrics")
    if not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Metrics outside [0, 1]")

    previous = pd.read_csv(
        REPORTS / "validation_user_metrics.csv",
        dtype={"user_id": str},
    )

    reference = previous.loc[
        previous["model"] == "two_stage",
        ["user_id", "cohort", "relevant_items"],
    ]
    matched = results.merge(
        reference,
        on="user_id",
        how="outer",
        suffixes=("", "_reference"),
        indicator=True,
        validate="one_to_one",
    )

    if not matched["_merge"].eq("both").all():
        raise ValueError("Evaluation user sets differ")
    if not matched["relevant_items"].eq(
        matched["relevant_items_reference"]
    ).all():
        raise ValueError("Evaluation target counts differ")
    if not matched["cohort"].eq(matched["cohort_reference"]).all():
        raise ValueError("Evaluation cohorts differ")

    combined = pd.concat(
        [
            previous[
                [
                    "user_id", "cohort", "model",
                    "recall_at_50", "ndcg_at_10",
                ]
            ],
            results[
                [
                    "user_id", "cohort", "model",
                    "recall_at_50", "ndcg_at_10",
                ]
            ],
        ],
        ignore_index=True,
    )

    comparisons = {}
    for cohort in ["overall", "warm_user", "cold_user"]:
        subset = combined
        if cohort != "overall":
            subset = combined.loc[combined["cohort"] == cohort]

        comparisons[cohort] = {
            str(model): {
                "users": len(group),
                "recall_at_50": float(group["recall_at_50"].mean()),
                "ndcg_at_10": float(group["ndcg_at_10"].mean()),
            }
            for model, group in subset.groupby("model", sort=True)
        }

    summary = {
        "evaluation_split": "validation",
        "catalog_policy": "Training-observed items only",
        "history_policy": "Frozen at training cutoff",
        "comparison": comparisons,
        "content_candidate_recall_macro": float(
            results["candidate_recall"].mean()
        ),
        "comparison_note": (
            "Final output budgets match: top 50 and top 10 metrics. "
            "Content uses a larger first-stage candidate pool."
        ),
        "cold_item_evaluation": False,
        "test_evaluated": False,
    }

    results.to_csv(
        REPORTS / "content_validation_user_metrics.csv", index=False
    )
    (REPORTS / "content_validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nCONTENT RANKER VALIDATION")
    print(json.dumps(summary, indent=2))
    print("\nNo models were retrained. Test outcomes were not scored.")


if __name__ == "__main__":
    main()