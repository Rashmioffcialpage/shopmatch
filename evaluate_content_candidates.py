from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(DATA / "train.parquet")
    validation = pd.read_parquet(DATA / "validation.parquet")
    popularity = pd.read_parquet(DATA / "popularity.parquet")

    for frame in [train, validation, popularity]:
        frame["item_id"] = frame["item_id"].astype(str)
    for frame in [train, validation]:
        frame["user_id"] = frame["user_id"].astype(str)

    embeddings = read_json(
        DATA / "validation_faiss_candidates.json"
    )
    content_training = read_json(
        DATA / "validation_content_training_catalog.json"
    )
    content_expanded = read_json(
        DATA / "validation_content_expanded_snapshot.json"
    )

    if not train["date"].max() < validation["date"].min():
        raise ValueError("Training and validation overlap")

    training_catalog = set(train["item_id"])

    histories = {
        str(user_id): set(group["item_id"].tolist())
        for user_id, group in train.groupby("user_id", sort=False)
    }

    popularity = popularity.sort_values(
        ["positive_users", "item_id"],
        ascending=[False, True],
        kind="stable",
    )
    popular_items = popularity["item_id"].tolist()

    positives = validation.loc[
        validation["positive"], ["user_id", "item_id"]
    ].drop_duplicates()

    rows = []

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
                if len(pop_candidates) == 50:
                    break

        embedding_candidates = embeddings.get(user_id, [])
        existing = set(pop_candidates) | set(embedding_candidates)

        training_content = {
            record["item_id"]
            for record in content_training.get(user_id, [])
        }
        expanded_content = {
            record["item_id"]
            for record in content_expanded.get(user_id, [])
        }

        if not training_content.issubset(training_catalog):
            raise ValueError("Training-content candidate outside catalog")

        pools = {
            "existing_union": existing,
            "plus_training_content": existing | training_content,
            "plus_expanded_content": existing | expanded_content,
        }

        for name, candidates in pools.items():
            if candidates & seen:
                raise ValueError("Previously reviewed candidate found")

            retrieved = candidates & relevant
            new_item_targets = relevant - training_catalog

            rows.append(
                {
                    "user_id": user_id,
                    "cohort": (
                        "warm_user"
                        if user_id in histories
                        else "cold_user"
                    ),
                    "has_content_profile": user_id in content_training,
                    "scenario": name,
                    "candidate_count": len(candidates),
                    "relevant_items": len(relevant),
                    "retrieved_items": len(retrieved),
                    "candidate_recall": len(retrieved) / len(relevant),
                    "additional_hits_vs_existing": len(
                        retrieved - existing
                    ),
                    "new_item_targets": len(new_item_targets),
                    "retrieved_new_item_targets": len(
                        candidates & new_item_targets
                    ),
                }
            )

    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("No eligible validation users")

    if results.duplicated(["user_id", "scenario"]).any():
        raise ValueError("Duplicate user-scenario rows")

    if not results.groupby("user_id").size().eq(3).all():
        raise ValueError("Users must appear in all three scenarios")

    values = results["candidate_recall"].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite candidate recall")
    if not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Candidate recall outside [0, 1]")

    summaries = {}

    for cohort in [
        "overall",
        "warm_user",
        "cold_user",
        "with_content_profile",
    ]:
        subset = results
        if cohort == "with_content_profile":
            subset = results.loc[results["has_content_profile"]]
        elif cohort != "overall":
            subset = results.loc[results["cohort"] == cohort]

        summaries[cohort] = {}

        for scenario, group in subset.groupby("scenario", sort=True):
            summaries[cohort][scenario] = {
                "users": len(group),
                "mean_candidate_count": float(
                    group["candidate_count"].mean()
                ),
                "candidate_recall_macro": float(
                    group["candidate_recall"].mean()
                ),
                "additional_hits_vs_existing": int(
                    group["additional_hits_vs_existing"].sum()
                ),
                "new_item_targets": int(
                    group["new_item_targets"].sum()
                ),
                "retrieved_new_item_targets": int(
                    group["retrieved_new_item_targets"].sum()
                ),
            }

    report = {
        "evaluation_split": "validation",
        "metric": "Candidate recall over the entire candidate pool",
        "candidate_budget_note": (
            "Existing pool has up to 100 items; content unions have "
            "up to 150. This is not a fixed-budget Recall@50 comparison."
        ),
        "expanded_catalog_note": (
            "Exploratory snapshot-availability assumption; "
            "not verified product-launch evaluation"
        ),
        "unavailable_targets": "Retained in denominators as misses",
        "results": summaries,
        "test_evaluated": False,
    }

    results.to_csv(
        REPORTS / "content_candidate_user_metrics.csv",
        index=False,
    )
    (REPORTS / "content_candidate_summary.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("CONTENT CANDIDATE EVALUATION")
    print(json.dumps(report, indent=2))
    print("\nNo models were retrained. Test outcomes were not scored.")


if __name__ == "__main__":
    main()