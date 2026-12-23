"""Business decision engine: one recommended action per customer.

Rules are checked in order and the first match wins. They live here, away from
model code, so they can be changed without touching how customers are scored. The
API, the saved predictions and every dashboard page all use them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping

HIGH_CHURN_RISK = 0.7
# Lifetime spend worth fighting for. This looks at past spend, not predicted CLV:
# the forecast already allows for the customer leaving, so nobody at high risk
# has a high one and a rule needing both could never apply.
VALUABLE_PAST_SPEND = 1_000.0
# Predicted spend over the next 90 days, about the top 2% of customers.
VIP_PREDICTED_SPEND = 2_000.0


@dataclass(frozen=True)
class CustomerSignals:
    """What the rules can see about a customer."""

    churn_probability: float
    predicted_clv: float
    past_spend: float
    segment: str

    @property
    def leaving(self) -> bool:
        return self.churn_probability > HIGH_CHURN_RISK


@dataclass(frozen=True)
class RecommendationRule:
    """Declarative rule definition for recommendation selection."""

    name: str
    predicate: Callable[[CustomerSignals], bool]
    priority: str
    action: str


RULES = [
    RecommendationRule(
        name="high_priority_retention",
        predicate=lambda c: c.leaving and c.past_spend >= VALUABLE_PAST_SPEND,
        priority="High",
        action="High Priority Retention (Discount + Personal Outreach)",
    ),
    RecommendationRule(
        name="vip_benefits",
        predicate=lambda c: c.predicted_clv >= VIP_PREDICTED_SPEND,
        priority="High",
        action="VIP Customer - Exclusive Benefits",
    ),
    RecommendationRule(
        # Low past spend: worth an automated offer, not personal time.
        name="offer_discount",
        predicate=lambda c: c.leaving,
        priority="Medium",
        action="Offer Discount",
    ),
    RecommendationRule(
        name="retention_campaign",
        predicate=lambda c: c.segment == "At Risk",
        priority="Medium",
        action="Send Retention Campaign",
    ),
    RecommendationRule(
        name="next_order",
        predicate=lambda c: c.segment == "New Customers",
        priority="Medium",
        action="Encourage Next Order",
    ),
]


def _signals(customer_data: Mapping[str, Any]) -> CustomerSignals:
    """Accept either spelling of the payload keys."""
    def first(*keys: str, default: Any) -> Any:
        return next((customer_data[key] for key in keys if key in customer_data), default)

    return CustomerSignals(
        churn_probability=float(first("churn_probability", "ChurnProbability", default=0.0)),
        predicted_clv=float(first("clv_prediction", "PredictedCLV", default=0.0)),
        past_spend=float(first("past_spend", "Monetary", default=0.0)),
        segment=str(first("cluster_label", "ClusterLabel", default="Unknown")),
    )


def get_recommendation(customer_data: Mapping[str, Any]) -> Dict[str, str]:
    """Recommend an action from a customer's scores.

    Args:
        customer_data: Mapping with clv_prediction (or PredictedCLV),
            churn_probability (or ChurnProbability), past_spend (or Monetary) and
            cluster_label (or ClusterLabel).

    Returns:
        Dictionary with CustomerSegment, PriorityLevel and RecommendedAction.
    """
    customer = _signals(customer_data)
    for rule in RULES:
        if rule.predicate(customer):
            priority, action = rule.priority, rule.action
            break
    else:
        priority, action = "Low", "Normal Engagement"

    return {
        "CustomerSegment": customer.segment,
        "PriorityLevel": priority,
        "RecommendedAction": action,
    }
