from pathlib import Path
import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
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
    "content_score",
    "has_content_score",
    "from_content",
]

PARAMETERS = {
    "objective": "lambdarank",
    "metric": "ndcg",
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

    source = DATA / "rerank_content_candidates.parquet"
    if not source.is_file():
        raise FileNotFoundError(source)

    print("Reading content-aware training candidates...", flush=True)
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

    values = data[FEATURES].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite features")
    del values

    group_stats = (
        data.groupby("user_id", sort=False)["label"]
        .agg(["size", "sum"])
    )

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
        raise ValueError("No informative ranking groups")

    groups = (
        training.groupby("user_id", sort=False)
        .size()
        .to_numpy(dtype=np.int32)
    )

    if int(groups.sum()) != len(training):
        raise ValueError("Invalid ranking group sizes")

    print(f"Candidate users: {len(group_stats):,}")
    print(f"Informative training users: {len(groups):,}")
    print(f"Training candidate rows: {len(training):,}")
    print("Training content-aware LambdaRank...", flush=True)

    model = lgb.LGBMRanker(**PARAMETERS)
    model.fit(
        training[FEATURES],
        training["label"].to_numpy(dtype=np.int32),
        group=groups,
        eval_at=[10],
    )

    smoke_scores = np.asarray(
        model.predict(training[FEATURES].iloc[:100]),
        dtype=np.float64,
    )
    if not np.isfinite(smoke_scores).all():
        raise ValueError("Non-finite prediction scores")

    model_path = MODELS / "content_ranker.txt"
    model.booster_.save_model(str(model_path))

    config = {
        "features": FEATURES,
        "parameters": PARAMETERS,
        "training_split": "rerank",
        "retrieval_training_split": "train",
        "catalog_policy": "Training-observed items only",
        "candidate_policy": (
            "Union of 50 popularity, 50 embedding, "
            "and 50 content candidates"
        ),
        "history_policy": "Frozen at training cutoff",
        "label_rule": "Positive novel-item feedback in rerank window",
        "zero_label": "Unobserved positive feedback, not confirmed dislike",
        "content_profile": (
            "Normalized mean of content vectors for distinct "
            "positive training-history items"
        ),
        "content_score_policy": (
            "Cosine score for every representable candidate"
        ),
        "model_file": model_path.name,
    }

    (MODELS / "content_ranker_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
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
        REPORTS / "content_ranker_feature_importance.csv",
        index=False,
    )

    summary = {
        "model": "Content-aware LightGBM LambdaRank",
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
        "trees_trained": model.booster_.num_trees(),
        "feature_count": len(FEATURES),
        "candidate_file_sha256": sha256(source),
        "model_file_sha256": sha256(model_path),
        "evaluation_policy": (
            "Retain all eligible users, including retrieval misses"
        ),
        "validation_evaluated": False,
        "test_evaluated": False,
    }

    (REPORTS / "content_ranker_training.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nCONTENT RANKER TRAINING")
    print(json.dumps(summary, indent=2))
    print("\nFEATURE IMPORTANCE")
    print(importance.to_string(index=False))
    print("\nSaved models/content_ranker.txt")
    print("Original ranker preserved. No validation or test scoring.")


if __name__ == "__main__":
    main()