from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

SEED = 42
DIMENSION = 64
EPOCHS = 5
BATCH_SIZE = 2048
LEARNING_RATE = 0.002
REGULARIZATION = 0.0001


class RetrievalModel(nn.Module):
    def __init__(
        self,
        user_count: int,
        item_count: int,
        dimension: int,
    ) -> None:
        super().__init__()
        self.user_embeddings = nn.Embedding(user_count, dimension)
        self.item_embeddings = nn.Embedding(item_count, dimension)

        nn.init.normal_(self.user_embeddings.weight, std=0.05)
        nn.init.normal_(self.item_embeddings.weight, std=0.05)

    def forward(
        self,
        users: torch.Tensor,
        positives: torch.Tensor,
        negatives: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        user_vectors = self.user_embeddings(users)
        positive_vectors = self.item_embeddings(positives)
        negative_vectors = self.item_embeddings(negatives)

        positive_scores = (user_vectors * positive_vectors).sum(dim=1)
        negative_scores = (user_vectors * negative_vectors).sum(dim=1)

        ranking_loss = F.softplus(
            negative_scores - positive_scores
        ).mean()

        penalty = (
            user_vectors.square().sum(dim=1)
            + positive_vectors.square().sum(dim=1)
            + negative_vectors.square().sum(dim=1)
        ).mean()

        return ranking_loss, penalty


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(PROCESSED / "train.parquet")
    positive_pairs = (
        train.loc[train["positive"], ["user_id", "item_id"]]
        .drop_duplicates()
        .sort_values(["user_id", "item_id"])
    )

    if positive_pairs.empty:
        raise ValueError("No positive training pairs")

    # Only users with positive training feedback get learned embeddings.
    user_ids = sorted(positive_pairs["user_id"].unique().tolist())

    # Keep all training-observed items in the catalog.
    item_ids = sorted(train["item_id"].unique().tolist())

    user_lookup = {
        user_id: index for index, user_id in enumerate(user_ids)
    }
    item_lookup = {
        item_id: index for index, item_id in enumerate(item_ids)
    }

    users = positive_pairs["user_id"].map(user_lookup).to_numpy(
        dtype=np.int64
    )
    items = positive_pairs["item_id"].map(item_lookup).to_numpy(
        dtype=np.int64
    )

    item_count = len(item_ids)

    # Avoid sampling any previously reviewed item as an unobserved negative,
    # including items that received a low rating.
    observed = (
        train.loc[
            train["user_id"].isin(user_lookup),
            ["user_id", "item_id"],
        ]
        .drop_duplicates()
        .copy()
    )
    observed_users = observed["user_id"].map(user_lookup).to_numpy(
        dtype=np.int64
    )
    observed_items = observed["item_id"].map(item_lookup).to_numpy(
        dtype=np.int64
    )
    observed_keys = np.unique(
        observed_users * item_count + observed_items
    )

    counts = np.bincount(
        observed_users, minlength=len(user_ids)
    )
    eligible = counts[users] < item_count
    users = users[eligible]
    items = items[eligible]

    if len(users) == 0:
        raise ValueError("No users have unobserved items to sample")

    model = RetrievalModel(
        len(user_ids), item_count, DIMENSION
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )
    rng = np.random.default_rng(SEED)
    training_log = []

    print(
        f"Training users: {len(user_ids):,} | "
        f"Catalog items: {item_count:,} | "
        f"Positive pairs: {len(users):,}"
    )

    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = rng.permutation(len(users))
        total_ranking_loss = 0.0
        total_objective = 0.0

        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            batch_users = users[batch]
            batch_items = items[batch]

            negatives = rng.integers(
                0, item_count, size=len(batch), dtype=np.int64
            )

            # Reject collisions with training history.
            for _ in range(1000):
                collisions = np.isin(
                    batch_users * item_count + negatives,
                    observed_keys,
                    assume_unique=False,
                )
                if not collisions.any():
                    break
                negatives[collisions] = rng.integers(
                    0,
                    item_count,
                    size=int(collisions.sum()),
                    dtype=np.int64,
                )
            else:
                raise RuntimeError("Negative sampling did not converge")

            user_tensor = torch.from_numpy(batch_users)
            positive_tensor = torch.from_numpy(batch_items)
            negative_tensor = torch.from_numpy(negatives)

            optimizer.zero_grad(set_to_none=True)
            ranking_loss, penalty = model(
                user_tensor, positive_tensor, negative_tensor
            )
            objective = ranking_loss + REGULARIZATION * penalty

            if not bool(torch.isfinite(objective)):
                raise ValueError("Training produced a non-finite loss")

            objective.backward()
            optimizer.step()

            total_ranking_loss += (
                float(ranking_loss.detach()) * len(batch)
            )
            total_objective += (
                float(objective.detach()) * len(batch)
            )

        metrics = {
            "epoch": epoch,
            "ranking_loss": total_ranking_loss / len(users),
            "regularized_objective": total_objective / len(users),
        }
        training_log.append(metrics)
        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Ranking loss: {metrics['ranking_loss']:.5f}"
        )

    model.eval()

    # Save the actual trained vectors; do not normalize them:
    # training scores use raw inner products.
    user_vectors = (
        model.user_embeddings.weight.detach().cpu().numpy().copy()
    )
    item_vectors = (
        model.item_embeddings.weight.detach().cpu().numpy().copy()
    )

    if not (
        np.isfinite(user_vectors).all()
        and np.isfinite(item_vectors).all()
    ):
        raise ValueError("Non-finite embeddings")

    np.save(MODELS / "user_vectors.npy", user_vectors)
    np.save(MODELS / "item_vectors.npy", item_vectors)

    (MODELS / "retrieval_ids.json").write_text(
        json.dumps(
            {"user_ids": user_ids, "item_ids": item_ids}
        ),
        encoding="utf-8",
    )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "dimension": DIMENSION,
            "user_count": len(user_ids),
            "item_count": item_count,
        },
        MODELS / "retrieval_model.pt",
    )

    summary = {
        "model": "BPR matrix factorization",
        "training_split": "train",
        "training_end": train["date"].max().isoformat(),
        "seed": SEED,
        "device": "cpu",
        "dimension": DIMENSION,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "regularization": REGULARIZATION,
        "learned_users": len(user_ids),
        "catalog_items": item_count,
        "positive_pairs_used": len(users),
        "negative_sampling": (
            "Uniform training-catalog items excluding all "
            "items reviewed by that user in training"
        ),
        "negative_interpretation": (
            "Unobserved items, not confirmed dislikes"
        ),
        "similarity": "Unnormalized inner product",
        "cold_user_policy": "Popularity fallback during serving",
        "cold_item_support": "Not implemented in this model",
        "training_log": training_log,
        "validation_evaluated": False,
        "test_evaluated": False,
    }

    (REPORTS / "retrieval_training.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nSaved model, embeddings, ID mappings, and training report.")
    print("Only training interactions were used.")
    print("Lower training loss does not establish ranking improvement.")


if __name__ == "__main__":
    main()