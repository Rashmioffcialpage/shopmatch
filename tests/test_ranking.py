import math

import pytest

from evaluate_validation import ranking_metrics


def test_perfect_ranking():
    recall, ndcg = ranking_metrics(["a", "b"], {"a", "b"})
    assert recall == pytest.approx(1.0)
    assert ndcg == pytest.approx(1.0)


def test_retrieval_miss_counts_as_zero():
    recall, ndcg = ranking_metrics(["x", "y"], {"a"})
    assert recall == 0.0
    assert ndcg == 0.0


def test_unavailable_target_remains_in_denominator():
    recall, ndcg = ranking_metrics(
        ["a"],
        {"a", "outside-catalog"},
    )
    assert recall == pytest.approx(0.5)
    assert ndcg == pytest.approx(
        1.0 / (1.0 + 1.0 / math.log2(3))
    )


def test_ndcg_discounts_lower_positions():
    recall, ndcg = ranking_metrics(["x", "a"], {"a"})
    assert recall == 1.0
    assert ndcg == pytest.approx(1.0 / math.log2(3))


def test_recall_stops_at_fifty():
    recommendations = [f"x{i}" for i in range(50)] + ["a"]
    recall, ndcg = ranking_metrics(recommendations, {"a"})
    assert recall == 0.0
    assert ndcg == 0.0


def test_ndcg_stops_at_ten():
    recommendations = [f"x{i}" for i in range(10)] + ["a"]
    recall, ndcg = ranking_metrics(recommendations, {"a"})
    assert recall == 1.0
    assert ndcg == 0.0


def test_empty_recommendations_are_misses():
    recall, ndcg = ranking_metrics([], {"a"})
    assert recall == 0.0
    assert ndcg == 0.0