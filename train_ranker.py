from pathlib import Path
import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

FEATURES = [
    "embedding_score",
    "has_user_embedding",
    "positive_users",
    "popularity_rank",
    "from_popularity",
    "from_embeddings",
    "history_items",
    "positive_history_items",
]

PARAMETERS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [10],
    "n_estimators": 200,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "max_depth": 5,
    "min_child_samples": 100,
    "reg_lambda": 5.0,
    "lambdarank_truncation_level": 20,
    "random_state": 42,
    "n_jobs": 2,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    source = PROCESSED / "rerank_candidates.parquet"
    if not source.is_file():
        raise FileNotFoundError(source)

    print("Reading rerank candidates...")
    data = pd.read_parquet(source)

    required = {"user_id", "item_id", "label", *FEATURES}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if data.empty:
        raise ValueError("Candidate data is empty")

    if data[list(required)].isna().any().any():
        raise ValueError("Missing candidate values")

    if data.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Duplicate user-item candidates")

    if not data["label"].isin([0, 1]).all():
        raise ValueError("Labels must be 0 or 1")

    feature_values = data[FEATURES].to_numpy(dtype=np.float64)
    if not np.isfinite(feature_values).all():
        raise ValueError("Non-finite feature values")
    del feature_values

    group_stats = (
        data.groupby("user_id", sort=False)["label"]
        .agg(["size", "sum"])
    )

    # LambdaRank learns comparisons between different relevance labels.
    # All-zero or all-one groups have no such comparisons.
    informative = (
        (group_stats["sum"] > 0)
        & (group_stats["sum"] < group_stats["size"])
    )
    training_users = set(group_stats.index[informative])

    training = (
        data.loc[data["user_id"].isin(training_users)]
        .sort_values(["user_id", "item_id"], kind="stable")
        .reset_index(drop=True)
    )

    if training.empty:
        raise ValueError("No groups contain both positive and zero labels")

    groups = (
        training.groupby("user_id", sort=False)
        .size()
        .to_numpy(dtype=np.int32)
    )

    if int(groups.sum()) != len(training):
        raise ValueError("Ranking group sizes do not match row count")

    print(f"Candidate users: {len(group_stats):,}")
    print(f"Informative training users: {len(groups):,}")
    print(f"Training candidate rows: {len(training):,}")
    print("Training LambdaRank...")

    model = lgb.LGBMRanker(**PARAMETERS)

    model.fit(
        training[FEATURES],
        training["label"].to_numpy(dtype=np.int32),
        group=groups,
    )

    # A numerical smoke check, not a recommendation-quality evaluation.
    smoke_predictions = np.asarray(
        model.predict(training[FEATURES].iloc[:100]),
        dtype=np.float64,
    )
    if not np.isfinite(smoke_predictions).all():
        raise ValueError("Model produced non-finite scores")

    model_path = MODELS / "ranker.txt"
    model.booster_.save_model(str(model_path))

    config = {
        "features": FEATURES,
        "parameters": PARAMETERS,
        "training_split": "rerank",
        "retrieval_training_split": "train",
        "candidate_policy": (
            "Union of top 50 popularity and top 50 embedding candidates; "
            "exclude training-reviewed items"
        ),
        "history_policy": "Frozen at training cutoff",
        "label_rule": "Positive novel-item feedback in rerank window",
        "zero_label": "Unobserved positive feedback, not confirmed dislike",
        "feature_source": "Training history and training-fitted retrieval",
        "model_file": model_path.name,
    }

    (MODELS / "ranker_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    importance = pd.DataFrame(
        {
            "feature": FEATURES,
            "gain": model.booster_.feature_importance(
                importance_type="gain"
            ),
            "splits": model.booster_.feature_importance(
                importance_type="split"
            ),
        }
    ).sort_values("gain", ascending=False)

    importance.to_csv(
        REPORTS / "ranker_feature_importance.csv", index=False
    )

    summary = {
        "model": "LightGBM LambdaRank",
        "candidate_users": len(group_stats),
        "informative_training_users": len(groups),
        "training_candidate_rows": len(training),
        "training_positive_rows": int(training["label"].sum()),
        "users_with_no_retrieved_positives": int(
            (group_stats["sum"] == 0).sum()
        ),
        "users_with_only_positive_candidates": int(
            (group_stats["sum"] == group_stats["size"]).sum()
        ),
        "training_group_policy": (
            "Exclude groups without different relevance labels"
        ),
        "evaluation_policy": (
            "Evaluate all eligible users, including users "
            "with no retrieved positive candidates"
        ),
        "trees_trained": model.booster_.num_trees(),
        "candidate_file_sha256": sha256(source),
        "model_file_sha256": sha256(model_path),
        "validation_evaluated": False,
        "test_evaluated": False,
    }

    (REPORTS / "ranker_training.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nRANKER TRAINING SUMMARY")
    print(json.dumps(summary, indent=2))
    print("\nFEATURE IMPORTANCE")
    print(importance.to_string(index=False))
    print("\nSaved ranker.txt and ranker_config.json in models/.")
    print("Ranking quality has not yet been evaluated.")
    print("Validation and test outcomes were not scored.")


if __name__ == "__main__":
    main()