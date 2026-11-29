from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)
    print(f"PASS — {message}")


def main() -> None:
    candidates = pd.read_parquet(
        DATA / "rerank_content_candidates.parquet"
    )
    train = pd.read_parquet(DATA / "train.parquet")
    rerank = pd.read_parquet(DATA / "rerank.parquet")

    for frame in [candidates, train, rerank]:
        for column in ["user_id", "item_id"]:
            frame[column] = frame[column].astype(str)

    config = json.loads(
        (ROOT / "models/content_ranker_config.json").read_text(
            encoding="utf-8"
        )
    )
    features = config["features"]

    require(not candidates.empty, "Candidate table is nonempty")
    require(
        not candidates[["user_id", "item_id"]].isna().any().any(),
        "Candidate identifiers are present",
    )
    require(
        not candidates.duplicated(["user_id", "item_id"]).any(),
        "Candidate user-item pairs are unique",
    )
    require(
        set(candidates["item_id"]).issubset(set(train["item_id"])),
        "All candidates belong to the training catalog",
    )
    require(
        bool(np.isfinite(
            candidates[features].to_numpy(dtype=np.float64)
        ).all()),
        "All ranking features are finite",
    )
    require(
        bool(candidates["label"].isin([0, 1]).all()),
        "Labels are binary",
    )

    keys = ["user_id", "item_id"]

    candidate_pairs = pd.MultiIndex.from_frame(candidates[keys])
    seen_pairs = pd.MultiIndex.from_frame(
        train[keys].drop_duplicates()
    )

    require(
        not candidate_pairs.isin(seen_pairs).any(),
        "No candidate was previously reviewed in training",
    )

    positive_pairs = pd.MultiIndex.from_frame(
        rerank.loc[rerank["positive"], keys].drop_duplicates()
    )
    expected_labels = candidate_pairs.isin(positive_pairs).astype(int)

    require(
        bool(np.array_equal(
            candidates["label"].to_numpy(),
            expected_labels,
        )),
        "Labels match positive rerank feedback",
    )

    source_columns = [
        "from_popularity",
        "from_embeddings",
        "from_content",
    ]
    require(
        bool(candidates[source_columns].isin([0, 1]).all().all()),
        "Candidate-source indicators are binary",
    )
    require(
        bool(candidates[source_columns].sum(axis=1).ge(1).all()),
        "Every candidate has a retrieval source",
    )

    for column in source_columns:
        maximum = candidates.groupby("user_id")[column].sum().max()
        require(
            maximum <= 50,
            f"{column} contributes at most 50 candidates per user",
        )

    sizes = candidates.groupby("user_id").size()
    require(
        bool(sizes.le(150).all()),
        "Candidate unions contain at most 150 items per user",
    )

    print(
        f"\nValidated {len(candidates):,} candidates "
        f"for {len(sizes):,} users."
    )
    print("No models were retrained or outcomes newly evaluated.")


if __name__ == "__main__":
    main()