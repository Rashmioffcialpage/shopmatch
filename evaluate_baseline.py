from pathlib import Path
import json
import math

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

RECALL_K = 50
NDCG_K = 10


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def summarize(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {"users": 0}

    catalog_ceiling = (
        frame["relevant_items_in_catalog"] / frame["relevant_items"]
    )

    return {
        "users": len(frame),
        "recall_at_50": float(frame["recall_at_50"].mean()),
        "ndcg_at_10": float(frame["ndcg_at_10"].mean()),
        "relevant_items": int(frame["relevant_items"].sum()),
        "relevant_items_in_catalog": int(
            frame["relevant_items_in_catalog"].sum()
        ),
        "catalog_recall_ceiling_macro": float(catalog_ceiling.mean()),
    }


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)

    train_path = PROCESSED / "train.parquet"
    evaluation_path = PROCESSED / "rerank.parquet"

    require(train_path.is_file(), f"Missing file: {train_path}")
    require(evaluation_path.is_file(), f"Missing file: {evaluation_path}")

    print("Reading prepared interactions...")
    train = pd.read_parquet(train_path)
    evaluation = pd.read_parquet(evaluation_path)

    required_columns = {"user_id", "item_id", "date", "positive"}

    for name, frame in [("train", train), ("rerank", evaluation)]:
        require(not frame.empty, f"{name}: dataset is empty")
        require(
            required_columns.issubset(frame.columns),
            f"{name}: missing required columns",
        )
        require(
            not bool(frame[list(required_columns)].isna().any().any()),
            f"{name}: missing required values",
        )
        require(
            pd.api.types.is_bool_dtype(frame["positive"]),
            f"{name}: positive must be a boolean column",
        )

        frame["date"] = pd.to_datetime(
            frame["date"], utc=True, errors="raise"
        )
        frame["user_id"] = frame["user_id"].astype(str)
        frame["item_id"] = frame["item_id"].astype(str)

    require(
        bool(train["date"].max() < evaluation["date"].min()),
        "Training and evaluation dates overlap",
    )

    print("Building training-only popularity ranking...")

    # Each user contributes at most one positive vote per item.
    positive_pairs = train.loc[
        train["positive"], ["user_id", "item_id"]
    ].drop_duplicates()

    popularity = (
        positive_pairs.groupby("item_id")
        .size()
        .rename("positive_users")
    )

    # The baseline can recommend only items observed during training.
    catalog: set[str] = set(train["item_id"].tolist())

    catalog_frame = pd.DataFrame({"item_id": sorted(catalog)})
    catalog_frame["positive_users"] = (
        catalog_frame["item_id"]
        .map(popularity)
        .fillna(0)
        .astype("int64")
    )

    catalog_frame = catalog_frame.sort_values(
        ["positive_users", "item_id"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)

    ranked_items = catalog_frame["item_id"].tolist()

    # Explicit set construction avoids relying on pandas .agg(set).
    # Previously reviewed items are excluded regardless of rating.
    histories: dict[str, set[str]] = {}

    for user_id, group in train.groupby("user_id", sort=False):
        histories[str(user_id)] = set(group["item_id"].tolist())

    known_users = set(histories)

    positive_evaluation = evaluation.loc[
        evaluation["positive"], ["user_id", "item_id"]
    ].drop_duplicates()

    require(
        not positive_evaluation.empty,
        "No positive feedback in the rerank split",
    )

    discounts = [
        1.0 / math.log2(rank + 2)
        for rank in range(NDCG_K)
    ]

    rows = []
    skipped_repeat_only_users = 0

    print("Evaluating popularity recommendations...")

    for user_id, group in positive_evaluation.groupby(
        "user_id", sort=True
    ):
        user_id = str(user_id)

        seen: set[str] = histories.get(user_id, set())
        positive_items: set[str] = set(group["item_id"].tolist())

        # Evaluate novel items only.
        relevant: set[str] = positive_items - seen

        if not relevant:
            skipped_repeat_only_users += 1
            continue

        recommendations: list[str] = []

        for item_id in ranked_items:
            if item_id not in seen:
                recommendations.append(item_id)

                if len(recommendations) >= RECALL_K:
                    break

        hits_at_50 = len(set(recommendations) & relevant)
        recall_at_50 = hits_at_50 / len(relevant)

        dcg = sum(
            discounts[rank]
            for rank, item_id in enumerate(
                recommendations[:NDCG_K]
            )
            if item_id in relevant
        )

        ideal_dcg = sum(
            discounts[:min(NDCG_K, len(relevant))]
        )

        ndcg_at_10 = dcg / ideal_dcg

        rows.append(
            {
                "user_id": user_id,
                "cohort": (
                    "warm_user"
                    if user_id in known_users
                    else "cold_user"
                ),
                "relevant_items": len(relevant),
                "relevant_items_in_catalog": len(relevant & catalog),
                "recall_at_50": recall_at_50,
                "ndcg_at_10": ndcg_at_10,
            }
        )

    results = pd.DataFrame(rows)

    require(not results.empty, "No eligible evaluation users")

    metric_values = results[
        ["recall_at_50", "ndcg_at_10"]
    ].to_numpy(dtype=np.float64)

    require(
        bool(np.isfinite(metric_values).all()),
        "Non-finite ranking metrics",
    )
    require(
        bool(
            (
                (metric_values >= 0)
                & (metric_values <= 1)
            ).all()
        ),
        "Ranking metrics outside [0, 1]",
    )
    require(
        not bool(results["user_id"].duplicated().any()),
        "Duplicate users in evaluation results",
    )

    summary = {
        "model": "training_positive_user_popularity",
        "evaluation_split": "rerank",
        "training_end": train["date"].max().isoformat(),
        "evaluation_start": evaluation["date"].min().isoformat(),
        "evaluation_end": evaluation["date"].max().isoformat(),
        "task": "Recommend items not reviewed before training cutoff",
        "relevance": "Rating >= 4; unique user-item targets",
        "catalog_policy": "Only items observed in training",
        "history_policy": "Frozen at training cutoff",
        "unavailable_targets": (
            "Retained in metric denominators; count as misses"
        ),
        "averaging": "Macro average across eligible users",
        "users_without_positive_feedback": int(
            evaluation["user_id"].nunique()
            - positive_evaluation["user_id"].nunique()
        ),
        "catalog_items": len(catalog),
        "skipped_repeat_only_users": skipped_repeat_only_users,
        "overall": summarize(results),
        "warm_users": summarize(
            results.loc[results["cohort"] == "warm_user"]
        ),
        "cold_users": summarize(
            results.loc[results["cohort"] == "cold_user"]
        ),
        "validation_evaluated": False,
        "test_evaluated": False,
    }

    results.to_csv(
        REPORTS / "baseline_rerank_users.csv",
        index=False,
    )

    catalog_frame.to_parquet(
        PROCESSED / "popularity.parquet",
        index=False,
    )

    (REPORTS / "baseline_rerank_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nPOPULARITY BASELINE")
    print(json.dumps(summary, indent=2))
    print("\nSaved baseline metrics and popularity ranking.")
    print("Validation and test outcomes were not scored.")


if __name__ == "__main__":
    main()