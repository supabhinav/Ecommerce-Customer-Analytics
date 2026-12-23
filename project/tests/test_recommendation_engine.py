"""Tests for the business rule engine.

Rules are ordered and first-match-wins, so precedence is behaviour worth pinning:
a customer who spent a lot and is about to leave must get personal outreach.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.recommendation_engine import RULES, get_recommendation

PREDICTIONS = Path(__file__).resolve().parents[1] / "models" / "customer_predictions.csv"


def _decide(churn=0.1, clv=100.0, spend=100.0, segment="Loyal Customers") -> dict:
    return get_recommendation({
        "ChurnProbability": churn, "PredictedCLV": clv, "Monetary": spend,
        "ClusterLabel": segment,
    })


def test_big_past_spender_about_to_leave_gets_personal_outreach():
    # Their predicted spend is low precisely because they are leaving.
    decision = _decide(churn=0.9, clv=60.0, spend=5000.0, segment="At Risk")
    assert decision["PriorityLevel"] == "High"
    assert "Personal Outreach" in decision["RecommendedAction"]


def test_small_past_spender_about_to_leave_gets_a_discount_only():
    decision = _decide(churn=0.9, spend=200.0)
    assert decision["RecommendedAction"] == "Offer Discount"
    assert decision["PriorityLevel"] == "Medium"


def test_high_predicted_spend_is_vip():
    assert "VIP" in _decide(clv=5000.0, spend=9000.0, segment="Champions")["RecommendedAction"]


@pytest.mark.parametrize(
    "segment,action",
    [
        ("At Risk", "Send Retention Campaign"),
        ("New Customers", "Encourage Next Order"),
        ("Loyal Customers", "Normal Engagement"),
    ],
)
def test_segment_decides_when_scores_are_unremarkable(segment, action):
    assert _decide(segment=segment)["RecommendedAction"] == action


def test_accepts_both_key_conventions():
    """predict.py and the notebooks use different key casing."""
    payload = {
        "clv_prediction": 60.0, "churn_probability": 0.9, "past_spend": 5000.0,
        "cluster_label": "At Risk",
    }
    assert get_recommendation(payload) == _decide(0.9, 60.0, 5000.0, "At Risk")


def test_missing_keys_do_not_raise():
    decision = get_recommendation({})
    assert decision["CustomerSegment"] == "Unknown"
    assert decision["PriorityLevel"] == "Low"


@pytest.mark.skipif(not PREDICTIONS.exists(), reason="models not trained")
@pytest.mark.parametrize("rule", RULES, ids=lambda rule: rule.name)
def test_every_rule_applies_to_real_customers(rule):
    """Made-up inputs can reach a rule that no real customer ever does."""
    customers = pd.read_csv(PREDICTIONS)
    if rule.name == "next_order" and "New Customers" not in set(customers["ClusterLabel"]):
        pytest.skip("saved models predate the New Customers segment")
    actions = [get_recommendation(row)["RecommendedAction"] for row in customers.to_dict("records")]
    assert actions.count(rule.action) >= 10
