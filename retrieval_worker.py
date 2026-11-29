from pathlib import Path
import json
import sys
import gc

import faiss
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"


def load_json(name):
    return json.loads((MODELS / name).read_text(encoding="utf-8"))


def main():
    print("Worker: loading training data", file=sys.stderr, flush=True)
    faiss.omp_set_num_threads(1)

    train = pd.read_parquet(
        DATA / "train.parquet",
        columns=["user_id", "item_id", "positive"],
    )
    train["user_id"] = train["user_id"].astype(str)
    train["item_id"] = train["item_id"].astype(str)

    print("Worker: loading embeddings and indexes", file=sys.stderr, flush=True)
    ids = load_json("retrieval_ids.json")
    content_ids = load_json("content_ids.json")["item_ids"]

    item_ids = ids["item_ids"]
    item_lookup = {item: i for i, item in enumerate(item_ids)}
    user_lookup = {
        user: i for i, user in enumerate(ids["user_ids"])
    }
    content_lookup = {
        item: i for i, item in enumerate(content_ids)
    }

    user_vectors = np.load(
        MODELS / "user_vectors.npy", mmap_mode="r"
    )
    item_vectors = np.ascontiguousarray(
        np.load(MODELS / "item_vectors.npy"), dtype=np.float32
    )
    content_vectors = np.load(MODELS / "content_vectors.npy")

    catalog = set(item_ids)
    if catalog != set(train["item_id"]):
        raise ValueError("Training catalog mismatch")

    embedding_index = faiss.IndexFlatIP(item_vectors.shape[1])
    embedding_index.add(item_vectors)

    content_catalog = [
        item for item in content_ids if item in catalog
    ]
    content_matrix = np.ascontiguousarray(
        content_vectors[
            [content_lookup[item] for item in content_catalog]
        ],
        dtype=np.float32,
    )
    content_index = faiss.IndexFlatIP(content_matrix.shape[1])
    content_index.add(content_matrix)

    print("Worker: building user histories", file=sys.stderr, flush=True)
    histories = {
        str(user): tuple(sorted(set(group["item_id"])))
        for user, group in train.groupby("user_id", sort=False)
    }
    print("Worker: building positive histories", file=sys.stderr, flush=True)
    positives = {
        str(user): tuple(sorted(set(group["item_id"])))
        for user, group in train.loc[train["positive"]].groupby(
            "user_id", sort=False
        )
    }

    print("Worker: loading popularity and titles", file=sys.stderr, flush=True)
    popularity = pd.read_parquet(DATA / "popularity.parquet")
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
        item: i for i, item in enumerate(popular_items, start=1)
    }

    products = pd.read_parquet(
        DATA / "products.parquet",
        columns=["item_id", "title"],
    )
    titles = dict(zip(products["item_id"], products["title"]))

    def search(index, query, search_ids, seen):
        seen_count = len(seen.intersection(search_ids))
        search_k = min(len(search_ids), 50 + seen_count)
        if search_k == 0:
            return []

        _, neighbors = index.search(
            np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32),
            search_k,
        )
        return [
            search_ids[int(i)]
            for i in neighbors[0]
            if i >= 0 and search_ids[int(i)] not in seen
        ][:50]

    def retrieve(user_id):
        seen = set(histories.get(user_id, ()))
        positive_history = positives.get(user_id, ())
        learned_user = user_id in user_lookup

        pop_candidates = []
        for item in popular_items:
            if item not in seen:
                pop_candidates.append(item)
                if len(pop_candidates) == 50:
                    break

        embedding_candidates = []
        if learned_user:
            embedding_candidates = search(
                embedding_index,
                user_vectors[user_lookup[user_id]],
                item_ids,
                seen,
            )

        positions = [
            content_lookup[item]
            for item in sorted(positive_history)
            if item in content_lookup
        ]
        profile = None
        if positions:
            vector = content_vectors[positions].mean(axis=0)
            length = float(np.linalg.norm(vector))
            if length > 1e-8:
                profile = vector / length

        content_candidates = []
        if profile is not None:
            content_candidates = search(
                content_index, profile, content_catalog, seen
            )

        candidates = sorted(
            set(pop_candidates)
            | set(embedding_candidates)
            | set(content_candidates)
        )
        if set(candidates) & seen:
            raise ValueError("Seen item in candidate pool")

        embedding_scores = {}
        if learned_user and candidates:
            scores = (
                item_vectors[[item_lookup[item] for item in candidates]]
                @ user_vectors[user_lookup[user_id]]
            )
            embedding_scores = dict(zip(candidates, scores))

        pop_set = set(pop_candidates)
        embedding_set = set(embedding_candidates)
        content_set = set(content_candidates)

        rows = []
        for item in candidates:
            has_content = profile is not None and item in content_lookup
            content_score = (
                float(content_vectors[content_lookup[item]] @ profile)
                if has_content else 0.0
            )
            sources = [
                name for name, items in [
                    ("popularity", pop_set),
                    ("embeddings", embedding_set),
                    ("content", content_set),
                ]
                if item in items
            ]

            title = titles.get(item, item)
            rows.append({
                "item_id": item,
                "title": title if isinstance(title, str) else item,
                "sources": sources,
                "features": {
                    "embedding_score": float(
                        embedding_scores.get(item, 0.0)
                    ),
                    "has_user_embedding": int(learned_user),
                    "positive_users": int(pop_counts[item]),
                    "popularity_rank": int(pop_ranks[item]),
                    "from_popularity": int(item in pop_set),
                    "from_embeddings": int(item in embedding_set),
                    "history_items": len(seen),
                    "positive_history_items": len(positive_history),
                    "content_score": content_score,
                    "has_content_score": int(has_content),
                    "from_content": int(item in content_set),
                },
            })

        return {
            "cohort": "warm_user" if user_id in histories else "cold_user",
            "has_user_embedding": learned_user,
            "has_content_profile": profile is not None,
            "candidates": rows,
        }

    # Release initialization tables before accepting requests.
    del train, products, popularity, ids, content_matrix
    gc.collect()

    # Return unused allocator pages on Linux when supported.
    if sys.platform.startswith("linux"):
        import ctypes
        libc = ctypes.CDLL(None)
        trim = getattr(libc, "malloc_trim", None)
        if trim is not None:
            trim(0)

    print("Worker: ready", file=sys.stderr, flush=True)
    print(json.dumps({"ready": True}), flush=True)

    for line in sys.stdin:
        try:
            request = json.loads(line)
            result = retrieve(request["user_id"])
            print(json.dumps(result, allow_nan=False), flush=True)
        except Exception as error:
            print(
                json.dumps({"error": str(error)}),
                flush=True,
            )


if __name__ == "__main__":
    main()