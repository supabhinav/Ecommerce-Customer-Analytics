"""Keep model inputs consistent when the what-if page changes a customer.

The page changes recency, orders and spend. Everything else a model reads has to
follow, and transactions are not available at scoring time, so this estimates it.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from src.baselines import SUMMARY_COLUMNS
from src.feature_engineering import ACTIVITY_WINDOWS, BEHAVIOUR_COLUMNS, DECAY_DAYS


def _changed_behaviour(
    original: pd.Series, recency: float, orders: float, monetary: float
) -> dict[str, float]:
    """Recent-activity inputs after a change to recency, orders and spend."""
    values = {column: float(original[column]) for column in BEHAVIOUR_COLUMNS}
    order_ratio = orders / float(original["Frequency"])
    spend_ratio = monetary / float(original["Monetary"]) if original["Monetary"] > 0 else 1.0
    later = recency - float(original["Recency"])

    for name in values:
        if "Orders" in name:
            values[name] *= order_ratio
        elif "Spend" in name:
            values[name] *= spend_ratio
        elif "Gap" in name:
            values[name] /= order_ratio
    values["LastOrderValue"] *= spend_ratio / order_ratio
    values["ActiveMonths"] = min(values["ActiveMonths"], orders)

    if later:
        for window in ACTIVITY_WINDOWS:
            count, spent = f"Orders{window}", f"Spend{window}"
            if recency - 1.0 > window:
                values[count] = values[spent] = 0.0
            else:
                values[count] = max(1.0, values[count])
                values[spent] = max(values["LastOrderValue"], values[spent])
        for name, days in DECAY_DAYS.items():
            values[name] = min(orders, values[name] * float(np.exp(-later / days)))

    values["SilenceRatio"] = recency / max(1.0, values["GapMedian"])
    values["SilenceMax"] = recency / max(1.0, values["GapMax"])
    return values


def apply_rfm_changes(original: pd.Series, overrides: Mapping[str, float]) -> dict[str, float]:
    """Work out how the other model inputs move with recency, orders and spend.

    Without this, moving a slider would change one input and leave dozens of
    related ones contradicting it. Inputs the caller sets directly are respected.
    Assumptions:

    - More days since the last purchase: the same history, observed for longer.
    - More orders: the same time span, bought more often. A one-time buyer has no
      span, so each added order is placed one average gap earlier.
    - Spend per repeat day moves with average spend per order.
    - Orders and spend in recent windows scale with the totals.
    """
    if any(column not in original.index for column in SUMMARY_COLUMNS):
        return {}

    repeat, last, observed, spend = (float(original[c]) for c in SUMMARY_COLUMNS)
    recency = float(overrides.get("Recency", original["Recency"]))
    orders = max(1.0, float(overrides.get("Frequency", original["Frequency"])))
    monetary = float(overrides.get("Monetary", original["Monetary"]))

    observed = max(last, observed + recency - float(original["Recency"]))

    added = orders - float(original["Frequency"])
    if added:
        new_repeat = max(0.0, repeat + added)
        if new_repeat == 0:
            observed, last = observed - last, 0.0
        elif repeat == 0:
            span = new_repeat * max(1.0, float(original["AvgInterPurchaseDays"]))
            observed, last = observed + span, span
        repeat = new_repeat

    before = float(original["Monetary"]) / float(original["Frequency"])
    after = monetary / orders
    if repeat == 0:
        spend = 0.0
    elif spend == 0:
        spend = after
    elif before > 0:
        spend *= after / before

    changed = dict(zip(SUMMARY_COLUMNS, (repeat, last, observed, spend)))
    if all(column in original.index for column in BEHAVIOUR_COLUMNS):
        changed.update(_changed_behaviour(original, recency, orders, monetary))
    return {column: value for column, value in changed.items() if column not in overrides}
