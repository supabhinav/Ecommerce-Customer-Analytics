"""Choose who to contact in a win-back campaign, and how to prove it worked.

A discount is not free: customers who would have ordered anyway use it too. Each
customer is therefore scored on expected profit, not on churn risk alone.

The data has no past campaigns, so the share of leavers an offer wins back is the
user's assumption. The plan reports the break-even share and keeps a random group
uncontacted, which is what turns the assumption into a measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Assumptions:
    """What the campaign costs and what it is expected to do."""

    budget: float = 5_000.0
    contact_cost: float = 1.0
    discount: float = 0.10
    margin: float = 0.40
    win_back_rate: float = 0.10
    max_quiet_days: int = 365
    holdout: float = 0.20

    def __post_init__(self) -> None:
        if self.budget < 0 or self.contact_cost <= 0:
            raise ValueError("The budget cannot be negative and contacting must cost something")
        if not 0 <= self.discount < self.margin <= 1:
            raise ValueError("The discount must be smaller than the profit margin")
        if not 0 <= self.win_back_rate <= 1 or not 0 <= self.holdout < 1:
            raise ValueError("Rates must be between 0 and 1")


@dataclass(frozen=True)
class CampaignPlan:
    """Selected customers with a contact or hold-out group, and the expected result."""

    customers: pd.DataFrame
    eligible: int
    cost: float
    profit: float
    break_even_rate: float | None
    strategies: pd.DataFrame


def expected_value(customers: pd.DataFrame, plan: Assumptions) -> pd.DataFrame:
    """Expected cost and profit of contacting each customer once.

    A customer won back is worth one order of their usual size. That is cautious:
    in past data, at-risk customers who returned spent 1.3 to 1.7 times that.
    """
    leave = customers["ChurnProbability"].to_numpy(float)
    order = customers["AverageBasketSize"].to_numpy(float)
    won_back = leave * plan.win_back_rate
    discount_cost = plan.discount * order * ((1.0 - leave) + won_back)
    cost = plan.contact_cost + discount_cost
    return customers.assign(
        ExpectedCost=cost, ExpectedProfit=won_back * order * plan.margin - cost)


def _spend(ranked: pd.DataFrame, budget: float) -> pd.DataFrame:
    """Take customers from the top until the budget is used."""
    return ranked[ranked["ExpectedCost"].cumsum() <= budget]


def plan_campaign(customers: pd.DataFrame, plan: Assumptions, seed: int = 42) -> CampaignPlan:
    """Pick the most profitable customers within budget and set aside a hold-out."""
    pool = customers[customers["Recency"] <= plan.max_quiet_days]
    valued = expected_value(pool, plan)
    worthwhile = valued[valued["ExpectedProfit"] > 0]
    ratio = worthwhile["ExpectedProfit"] / worthwhile["ExpectedCost"]
    chosen = _spend(worthwhile.loc[ratio.sort_values(ascending=False, kind="stable").index],
                    plan.budget)

    order = np.random.default_rng(seed).permutation(len(chosen))
    held_out = order < round(len(chosen) * plan.holdout)
    chosen = chosen.assign(Group=np.where(held_out, "Hold out", "Contact"))
    contacted = chosen[chosen["Group"] == "Contact"]

    # Profit is zero where rate * leave * order * (margin - discount) equals the
    # contact cost plus the discount given to people who would have ordered anyway.
    gain = (contacted["ChurnProbability"] * contacted["AverageBasketSize"]).sum() \
        * (plan.margin - plan.discount)
    fixed = (plan.contact_cost + plan.discount * contacted["AverageBasketSize"]
             * (1.0 - contacted["ChurnProbability"])).sum()

    rankings = {
        "This plan": chosen,
        "Highest churn risk first": _spend(
            valued.sort_values("ChurnProbability", ascending=False), plan.budget),
        "Biggest spenders first": _spend(
            valued.sort_values("Monetary", ascending=False), plan.budget),
    }
    strategies = pd.DataFrame([
        {"Strategy": name, "Customers": len(group), "Cost": group["ExpectedCost"].sum(),
         "Profit": group["ExpectedProfit"].sum()}
        for name, group in rankings.items()
    ])
    return CampaignPlan(
        customers=chosen, eligible=len(pool), cost=float(contacted["ExpectedCost"].sum()),
        profit=float(contacted["ExpectedProfit"].sum()),
        break_even_rate=float(fixed / gain) if gain > 0 else None, strategies=strategies,
    )


def smallest_detectable_lift(
    baseline: float, contacted: int, held_out: int, power: float = 0.8, alpha: float = 0.05
) -> float | None:
    """Smallest rise in the share who order that the test would reliably notice.

    Two-sided comparison of two proportions, using the baseline's variance.
    """
    if min(contacted, held_out) < 2:
        return None
    normal = NormalDist()
    z = normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)
    return z * sqrt(baseline * (1 - baseline) * (1 / contacted + 1 / held_out))
