from pathlib import Path
import json

import faiss
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"


def main() -> None:
    faiss.omp_set_num_threads(1)

    train = pd.read_parquet(DATA / "train.parquet")
    validation = pd.read_parquet(DATA / "validation.parquet")

    mappings = json.loads(
        (MODELS / "retrieval_ids.json").read_text(encoding="utf-8")
    )
    user_lookup = {
        user_id: i
        for i, user_id in enumerate(mappings["user_ids"])
    }
    item_ids = mappings["item_ids"]

    user_vectors = np.ascontiguousarray(
        np.load(MODELS / "user_vectors.npy"), dtype=np.float32
    )
    item_vectors = np.ascontiguousarray(
        np.load(MODELS / "item_vectors.npy"), dtype=np.float32
    )

    if user_vectors.shape[0] != len(user_lookup):
        raise ValueError("User mapping mismatch")
    if item_vectors.shape[0] != len(item_ids):
        raise ValueError("Item mapping mismatch")
    if set(item_ids) != set(train["item_id"]):
        raise ValueError("Catalog mismatch")

    index = faiss.IndexFlatIP(item_vectors.shape[1])
    index.add(item_vectors)

    histories = {
        str(user_id): set(group["item_id"].tolist())
        for user_id, group in train.groupby("user_id", sort=False)
    }

    # Retrieve for all validation user IDs, without using ratings
    # or targets to select candidate items.
    validation_users = sorted(validation["user_id"].unique().tolist())
    retrieved = {}

    for user_id in validation_users:
        user_id = str(user_id)
        if user_id not in user_lookup:
            continue

        seen = histories.get(user_id, set())
        position = user_lookup[user_id]
        query = user_vectors[position:position + 1]

        _, neighbors = index.search(
            query, min(len(item_ids), 50 + len(seen))
        )

        candidates = [
            item_ids[int(i)]
            for i in neighbors[0]
            if i >= 0 and item_ids[int(i)] not in seen
        ][:50]

        retrieved[user_id] = candidates

    output = DATA / "validation_faiss_candidates.json"
    output.write_text(
        json.dumps(retrieved), encoding="utf-8"
    )

    print(f"PASS — saved FAISS candidates for {len(retrieved):,} users.")
    print(f"Saved: {output}")
    print("LightGBM was not imported.")


if __name__ == "__main__":
    main()