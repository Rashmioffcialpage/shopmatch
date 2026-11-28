from pathlib import Path
import json
import math

import httpx
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client():
    with httpx.Client(
        base_url="http://127.0.0.1:8000",
        timeout=60,
    ) as connection:
        yield connection


def check_recommendations(data, count):
    items = data["recommendations"]

    assert len(items) == count
    assert len({item["item_id"] for item in items}) == count
    assert [item["rank"] for item in items] == list(
        range(1, count + 1)
    )

    scores = [item["score"] for item in items]
    assert all(math.isfinite(score) for score in scores)
    assert scores == sorted(scores, reverse=True)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["recommendation_endpoint_ready"] is True


def test_cold_user(client):
    response = client.post(
        "/recommendations",
        json={"user_id": "new-demo-user", "top_k": 10},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["cohort"] == "cold_user"
    assert data["has_user_embedding"] is False
    check_recommendations(data, 10)


def test_warm_user_excludes_history(client):
    mappings = json.loads(
        (ROOT / "models/retrieval_ids.json").read_text(
            encoding="utf-8"
        )
    )
    user_id = str(mappings["user_ids"][0])

    train = pd.read_parquet(
        ROOT / "data/processed/train.parquet",
        columns=["user_id", "item_id"],
    )
    seen = set(
        train.loc[
            train["user_id"].astype(str) == user_id,
            "item_id",
        ].astype(str)
    )

    response = client.post(
        "/recommendations",
        json={"user_id": user_id, "top_k": 10},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["cohort"] == "warm_user"
    assert data["has_user_embedding"] is True
    check_recommendations(data, 10)

    recommended = {
        item["item_id"] for item in data["recommendations"]
    }
    assert not recommended.intersection(seen)


@pytest.mark.parametrize(
    "payload",
    [
        {"user_id": "demo", "top_k": 0},
        {"user_id": "demo", "top_k": 51},
        {"user_id": "demo", "top_k": "10"},
        {"user_id": "demo", "top_k": True},
        {"user_id": "", "top_k": 10},
        {"user_id": "   ", "top_k": 10},
        {"user_id": "demo", "unexpected": True},
    ],
)
def test_invalid_requests(client, payload):
    response = client.post("/recommendations", json=payload)
    assert response.status_code == 422