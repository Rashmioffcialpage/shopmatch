from pathlib import Path
import gzip
import hashlib
import json

import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    ratings_path = RAW / "Luxury_Beauty.csv"
    metadata_path = RAW / "meta_Luxury_Beauty.json.gz"

    print("Reading interactions...")
    data = pd.read_csv(
        ratings_path,
        header=None,
        names=["item_id", "user_id", "rating", "timestamp"],
        dtype={"item_id": "string", "user_id": "string"},
    )

    if data.isna().any().any():
        raise ValueError("Missing interaction values")
    if not data["rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5")

    original_rows = len(data)
    data = data.drop_duplicates().copy()
    exact_duplicates_removed = original_rows - len(data)

    data["date"] = pd.to_datetime(
        data["timestamp"], unit="s", utc=True, errors="raise"
    )

    # Keep distinct ratings/events for the same user-item pair.
    # Later evaluation will define how repeated items are handled.
    data = data.sort_values(
        ["date", "user_id", "item_id", "rating"],
        kind="stable",
    ).reset_index(drop=True)

    # Positive feedback is a modeling definition, not a purchase label.
    data["positive"] = data["rating"].ge(4)

    print("Reading product metadata...")
    products_by_id: dict[str, dict] = {}
    metadata_rows = 0
    duplicate_metadata_rows = 0
    conflicting_metadata_rows = 0

    with gzip.open(metadata_path, "rt", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            item_id = record.get("asin")
            if not isinstance(item_id, str) or not item_id.strip():
                raise ValueError("Metadata contains an invalid product ID")

            metadata_rows += 1
            if item_id in products_by_id:
                duplicate_metadata_rows += 1
                if record != products_by_id[item_id]:
                    conflicting_metadata_rows += 1
                continue

            # Deterministic policy: retain the first record per product.
            products_by_id[item_id] = record

    products = []
    for item_id, record in sorted(products_by_id.items()):
        products.append(
            {
                "item_id": item_id,
                "title": record.get("title", ""),
                "brand": record.get("brand", ""),
                "categories_json": json.dumps(
                    record.get("category", []), ensure_ascii=False
                ),
                "description_json": json.dumps(
                    record.get("description", []), ensure_ascii=False
                ),
            }
        )

    pd.DataFrame(products).to_parquet(
        PROCESSED / "products.parquet", index=False
    )

    # Do not discard interactions lacking metadata.
    data["has_metadata"] = data["item_id"].isin(products_by_id)

    # Global time boundaries, rounded to whole UTC days.
    # Events on the same day stay together.
    days = data["date"].dt.floor("D")
    boundaries = [
        days.quantile(fraction, interpolation="nearest")
        for fraction in (0.70, 0.80, 0.90)
    ]
    train_end, rerank_end, validation_end = boundaries

    if not train_end < rerank_end < validation_end:
        raise ValueError("Time boundaries are not distinct")

    masks = {
        "train": days <= train_end,
        "rerank": (days > train_end) & (days <= rerank_end),
        "validation": (days > rerank_end) & (days <= validation_end),
        "test": days > validation_end,
    }

    summaries = {}
    assigned_rows = 0
    previous_end = None
    previous_users: set[str] = set()
    previous_items: set[str] = set()

    for name, mask in masks.items():
        split = data.loc[mask].copy()
        if split.empty:
            raise ValueError(f"Empty split: {name}")

        start = split["date"].min()
        end = split["date"].max()
        if previous_end is not None and not previous_end < start:
            raise ValueError("Chronological splits overlap")

        summaries[name] = {
            "rows": len(split),
            "users": int(split["user_id"].nunique()),
            "items": int(split["item_id"].nunique()),
            "positive_rows": int(split["positive"].sum()),
            "start": start.isoformat(),
            "end": end.isoformat(),
            "rows_with_users_unseen_in_earlier_splits": int(
                (~split["user_id"].isin(previous_users)).sum()
            ),
            "rows_with_items_unseen_in_earlier_splits": int(
                (~split["item_id"].isin(previous_items)).sum()
            ),
        }

        split.to_parquet(PROCESSED / f"{name}.parquet", index=False)
        assigned_rows += len(split)
        previous_end = end
        previous_users.update(split["user_id"].tolist())
        previous_items.update(split["item_id"].tolist())

    if assigned_rows != len(data):
        raise ValueError("Some interactions were lost or assigned twice")

    report = {
        "source_rows": original_rows,
        "exact_duplicates_removed": exact_duplicates_removed,
        "retained_rows": len(data),
        "metadata_rows": metadata_rows,
        "unique_metadata_products": len(products_by_id),
        "duplicate_metadata_rows": duplicate_metadata_rows,
        "conflicting_metadata_rows": conflicting_metadata_rows,
        "metadata_deduplication": "Keep first record per item ID",
        "interaction_products_missing_metadata": int(
            data.loc[~data["has_metadata"], "item_id"].nunique()
        ),
        "positive_feedback_rule": "Rating >= 4",
        "split_rule": "Global chronological 70/10/10/10; whole UTC days",
        "splits": summaries,
        "source_sha256": {
            ratings_path.name: file_hash(ratings_path),
            metadata_path.name: file_hash(metadata_path),
        },
    }

    (REPORTS / "data_preparation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\nDATA PREPARATION")
    print(json.dumps(report, indent=2))
    print("\nSaved products and four interaction splits.")
    print("No models trained; test outcomes have not been scored.")


if __name__ == "__main__":
    main()