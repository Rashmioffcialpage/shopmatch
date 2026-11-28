from pathlib import Path
import html
import json
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

SEED = 42


def flatten_text(value: object) -> str:
    if isinstance(value, list):
        return " ".join(flatten_text(part) for part in value)
    if isinstance(value, str):
        return value
    return ""


def clean_text(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_json_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return flatten_text(json.loads(value))


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    products = pd.read_parquet(DATA / "products.parquet")
    train = pd.read_parquet(
        DATA / "train.parquet", columns=["item_id"]
    )
    train_items = set(train["item_id"].astype(str))

    required = {
        "item_id",
        "title",
        "brand",
        "categories_json",
        "description_json",
    }
    if not required.issubset(products.columns):
        raise ValueError("Product metadata is missing required columns")

    products["item_id"] = products["item_id"].astype(str)
    if products["item_id"].duplicated().any():
        raise ValueError("Duplicate product IDs")

    products = products.sort_values("item_id").reset_index(drop=True)

    texts = []
    for record in products.to_dict("records"):
        title = flatten_text(record["title"])
        brand = flatten_text(record["brand"])
        categories = parse_json_text(record["categories_json"])
        description = parse_json_text(record["description_json"])

        texts.append(
            clean_text(
                f"{title} {brand} {categories} {description}"
            )
        )

    products["content_text"] = texts
    usable = products["content_text"].str.len().gt(0)
    excluded_empty = int((~usable).sum())

    products = products.loc[usable].reset_index(drop=True)
    fit_mask = products["item_id"].isin(train_items)

    if int(fit_mask.sum()) < 3:
        raise ValueError("Too few training products with usable metadata")

    print("Fitting TF-IDF on training-catalog metadata...")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_features=20000,
        sublinear_tf=True,
        dtype=np.float32,
    )

    train_matrix = vectorizer.fit_transform(
        products.loc[fit_mask, "content_text"]
    )

    dimension = min(
        64,
        train_matrix.shape[0] - 1,
        train_matrix.shape[1] - 1,
    )
    if dimension < 2:
        raise ValueError("Insufficient vocabulary for content embeddings")

    print(f"Fitting {dimension}-dimensional content projection...")

    projection = TruncatedSVD(
        n_components=dimension,
        random_state=SEED,
    )
    projection.fit(train_matrix)

    # Transform all metadata products with the training-fitted model.
    all_matrix = vectorizer.transform(products["content_text"])
    vectors = projection.transform(all_matrix)
    vectors = normalize(vectors, norm="l2").astype(np.float32)

    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite content vectors")

    # Products with no representable content cannot support cosine search.
    nonzero = np.linalg.norm(vectors, axis=1) > 0
    excluded_zero = int((~nonzero).sum())

    products = products.loc[nonzero].reset_index(drop=True)
    vectors = np.ascontiguousarray(vectors[nonzero])

    if len(products) == 0:
        raise ValueError("No usable content vectors")

    item_ids = products["item_id"].tolist()

    np.save(MODELS / "content_vectors.npy", vectors)
    (MODELS / "content_ids.json").write_text(
        json.dumps({"item_ids": item_ids}),
        encoding="utf-8",
    )

    joblib.dump(
        {
            "vectorizer": vectorizer,
            "projection": projection,
            "normalize": True,
        },
        MODELS / "content_encoder.joblib",
    )

    summary = {
        "method": "TF-IDF + truncated SVD + L2 normalization",
        "seed": SEED,
        "dimension": dimension,
        "vocabulary_size": len(vectorizer.vocabulary_),
        "fit_products": int(fit_mask.sum()),
        "embedded_products": len(item_ids),
        "embedded_training_products": sum(
            item_id in train_items for item_id in item_ids
        ),
        "embedded_products_absent_from_training": sum(
            item_id not in train_items for item_id in item_ids
        ),
        "excluded_empty_metadata": excluded_empty,
        "excluded_zero_vectors": excluded_zero,
        "features": ["title", "brand", "category", "description"],
        "excluded_features": [
            "sales rank",
            "also-bought links",
            "also-viewed links",
            "ratings",
        ],
        "fit_policy": "Training-catalog metadata only",
        "availability_limitation": (
            "Metadata is a snapshot without reliable catalog "
            "availability timestamps. Embedding a product does "
            "not establish that it was available at a past cutoff."
        ),
        "validation_scored": False,
        "test_scored": False,
    }

    (REPORTS / "content_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nCONTENT EMBEDDING SUMMARY")
    print(json.dumps(summary, indent=2))
    print("\nSaved content encoder, vectors, and item mappings.")
    print("No validation or test outcomes were used.")


if __name__ == "__main__":
    main()