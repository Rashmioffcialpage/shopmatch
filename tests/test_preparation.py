import gzip
import json

import pandas as pd
import pytest

import prepare_data


def write_inputs(tmp_path, monkeypatch, invalid_rating=False):
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    reports = tmp_path / "reports"
    raw.mkdir()

    monkeypatch.setattr(prepare_data, "RAW", raw)
    monkeypatch.setattr(prepare_data, "PROCESSED", processed)
    monkeypatch.setattr(prepare_data, "REPORTS", reports)

    rows = []
    start = pd.Timestamp("2020-01-01", tz="UTC")

    for day in range(100):
        timestamp = int(
            (start + pd.Timedelta(days=day)).timestamp()
        )
        rows.extend([
            ["a", "u1", 5.0, timestamp],
            ["missing-metadata", "u2", 3.0, timestamp],
        ])

    rows.append(rows[0].copy())

    if invalid_rating:
        rows[0][2] = 6.0

    pd.DataFrame(rows).to_csv(
        raw / "Luxury_Beauty.csv",
        index=False,
        header=False,
    )

    with gzip.open(
        raw / "meta_Luxury_Beauty.json.gz",
        "wt",
        encoding="utf-8",
    ) as stream:
        for record in [
            {"asin": "a", "title": "First title"},
            {"asin": "a", "title": "Later title"},
        ]:
            stream.write(json.dumps(record) + "\n")

    return processed, reports


def test_preparation_preserves_data_and_chronology(
    tmp_path, monkeypatch
):
    processed, reports = write_inputs(tmp_path, monkeypatch)
    prepare_data.main()

    frames = [
        pd.read_parquet(processed / f"{name}.parquet")
        for name in ["train", "rerank", "validation", "test"]
    ]

    combined = pd.concat(frames, ignore_index=True)

    # Remove exact duplicates, retain distinct review events.
    assert len(combined) == 200
    assert not combined.duplicated(
        ["item_id", "user_id", "rating", "timestamp"]
    ).any()
    assert combined.loc[
        combined["item_id"] == "a", "timestamp"
    ].nunique() == 100

    # Missing metadata must not silently remove interactions.
    missing = combined.loc[
        combined["item_id"] == "missing-metadata"
    ]
    assert len(missing) == 100
    assert not missing["has_metadata"].any()

    assert combined["positive"].eq(
        combined["rating"].ge(4)
    ).all()

    for earlier, later in zip(frames, frames[1:]):
        assert not earlier.empty
        assert not later.empty
        assert earlier["date"].max() < later["date"].min()
        assert not (
            set(earlier["date"].dt.floor("D"))
            & set(later["date"].dt.floor("D"))
        )

    products = pd.read_parquet(
        processed / "products.parquet"
    )
    assert len(products) == 1
    assert products.iloc[0]["title"] == "First title"

    report = json.loads(
        (reports / "data_preparation.json").read_text()
    )
    assert report["exact_duplicates_removed"] == 1
    assert report["conflicting_metadata_rows"] == 1
    assert report["interaction_products_missing_metadata"] == 1


def test_invalid_rating_is_rejected(tmp_path, monkeypatch):
    write_inputs(tmp_path, monkeypatch, invalid_rating=True)

    with pytest.raises(ValueError, match="Ratings"):
        prepare_data.main()