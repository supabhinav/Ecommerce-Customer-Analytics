"""Simple models that any machine-learning model has to beat.

- Recency alone, for churn.
- Past spending rate, for CLV.
- BG/NBD with Gamma-Gamma, the standard probabilistic model for customers who
  can leave without telling anyone. It answers both questions and needs no
  labels: it is fitted to purchase histories only. It is also a candidate for
  going live, and does so when it wins on validation.

BG/NBD: Fader, Hardie & Lee (2005). Gamma-Gamma: Fader & Hardie (2013).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import factorial
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1

SUMMARY_COLUMNS = ["RepeatDays", "LastRepeatAge", "ObservedDays", "RepeatSpend"]


def purchase_summary(history: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Per-customer inputs for BG/NBD and Gamma-Gamma.

    RepeatDays: days with a purchase, after the first such day.
    LastRepeatAge: days from first to last purchase day.
    ObservedDays: days from first purchase to the cutoff.
    RepeatSpend: average spend on a repeat day (0 when there are none).
    """
    daily = (
        history.assign(Day=history["InvoiceDate"].dt.normalize())
        .groupby(["CustomerID", "Day"], as_index=False)["TotalAmount"].sum()
    )
    first_day = daily.groupby("CustomerID")["Day"].transform("min")
    repeat = daily[daily["Day"] > first_day]

    summary = daily.groupby("CustomerID")["Day"].agg(["min", "max", "count"])
    result = pd.DataFrame({
        "RepeatDays": summary["count"] - 1.0,
        "LastRepeatAge": (summary["max"] - summary["min"]).dt.days.astype(float),
        "ObservedDays": (cutoff.normalize() - summary["min"]).dt.days.astype(float),
    })
    result["RepeatSpend"] = repeat.groupby("CustomerID")["TotalAmount"].mean()
    result["RepeatSpend"] = result["RepeatSpend"].fillna(0.0)
    return result.reset_index()


def _fit_positive(negative_log_likelihood, start: list[float], name: str) -> np.ndarray:
    """Minimise over positive parameters by searching in log space."""
    fitted = minimize(
        lambda log_params: negative_log_likelihood(np.exp(log_params)),
        np.log(start),
        method="L-BFGS-B",
        bounds=[(-9.0, 12.0)] * len(start),
    )
    if not np.isfinite(fitted.fun):
        raise RuntimeError(f"{name} did not converge: {fitted.message}")
    return np.exp(fitted.x)


@dataclass(frozen=True)
class BgNbdGammaGamma:
    """Fitted purchase-timing (r, alpha, a, b) and spend (p, q, v) parameters."""

    r: float
    alpha: float
    a: float
    b: float
    p: float
    q: float
    v: float

    @classmethod
    def fit(cls, summary: pd.DataFrame) -> "BgNbdGammaGamma":
        x, last, observed, spend = (summary[c].to_numpy(dtype=float) for c in SUMMARY_COLUMNS)

        def timing(params: np.ndarray) -> float:
            r, alpha, a, b = params
            shared = (
                gammaln(r + x) - gammaln(r) + r * np.log(alpha)
                + gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
            )
            still_active = -(r + x) * np.log(alpha + observed)
            left = np.where(
                x > 0,
                np.log(a) - np.log(b + np.maximum(x, 1.0) - 1.0)
                - (r + x) * np.log(alpha + last),
                -np.inf,
            )
            return -float(np.mean(shared + np.logaddexp(still_active, left)))

        buyers = (x > 0) & (spend > 0)
        n, m = x[buyers], spend[buyers]
        if len(n) == 0:
            raise ValueError("Gamma-Gamma needs at least one customer with a repeat purchase")
        # Spend is rescaled so the optimiser sees numbers near 1.
        scale = float(np.mean(m))
        m = m / scale

        def value(params: np.ndarray) -> float:
            p, q, v = params
            return -float(np.mean(
                gammaln(p * n + q) - gammaln(p * n) - gammaln(q) + q * np.log(v)
                + (p * n - 1.0) * np.log(m) + p * n * np.log(n)
                - (p * n + q) * np.log(v + m * n)
            ))

        r, alpha, a, b = _fit_positive(timing, [0.5, 30.0, 0.5, 2.0], "BG/NBD")
        p, q, v = _fit_positive(value, [2.0, 3.0, 1.0], "Gamma-Gamma")
        return cls(r, alpha, a, b, p, q, v * scale)

    def probability_active(self, summary: pd.DataFrame) -> np.ndarray:
        x, last, observed, _ = (summary[c].to_numpy(dtype=float) for c in SUMMARY_COLUMNS)
        log_odds_left = (
            np.log(self.a) - np.log(self.b + np.maximum(x, 1.0) - 1.0)
            + (self.r + x) * (np.log(self.alpha + observed) - np.log(self.alpha + last))
        )
        # A customer with no repeat purchase has had no chance to drop out yet.
        return np.where(x > 0, 1.0 / (1.0 + np.exp(np.minimum(log_odds_left, 700.0))), 1.0)

    def churn_probability(self, summary: pd.DataFrame, horizon_days: float) -> np.ndarray:
        """Probability of no purchase within the horizon."""
        x = summary["RepeatDays"].to_numpy(dtype=float)
        observed = summary["ObservedDays"].to_numpy(dtype=float)
        silent_if_active = (
            (self.alpha + observed) / (self.alpha + observed + horizon_days)
        ) ** (self.r + x)
        return 1.0 - self.probability_active(summary) * (1.0 - silent_if_active)

    def expected_purchases(self, summary: pd.DataFrame, horizon_days: float) -> np.ndarray:
        """Expected number of purchase days within the horizon."""
        r, a, b = self.r, self.a, self.b
        if abs(a - 1.0) < 1e-6:  # The closed form divides by (a - 1).
            a = 1.0 + 1e-6
        x = summary["RepeatDays"].to_numpy(dtype=float)
        observed = summary["ObservedDays"].to_numpy(dtype=float)
        z = horizon_days / (self.alpha + observed + horizon_days)
        # Euler's transformation of the published formula. The original
        # overflows for customers with many purchases; this form does not.
        shrink = (1.0 - z) ** (a - 1.0) * hyp2f1(a + b - 1.0 - r, a - 1.0, a + b + x - 1.0, z)
        while_active = (a + b + x - 1.0) / (a - 1.0) * (1.0 - shrink)
        return np.clip(while_active * self.probability_active(summary), 0.0, None)

    def expected_spend(self, summary: pd.DataFrame) -> np.ndarray:
        """Expected spend per purchase day, pulled towards the average."""
        x = summary["RepeatDays"].to_numpy(dtype=float)
        spend = summary["RepeatSpend"].to_numpy(dtype=float)
        denominator = np.maximum(self.p * x + self.q - 1.0, 1e-6)
        return self.p * (self.v + x * spend) / denominator

    def clv(self, summary: pd.DataFrame, horizon_days: float) -> np.ndarray:
        return self.expected_purchases(summary, horizon_days) * self.expected_spend(summary)


class _HistoryModel:
    """Shared behaviour of the two deployable BG/NBD models.

    Unlike the machine-learning candidates, these are fitted on the customers
    being scored: purchase histories need no labels, so nothing leaks.
    """

    feature_columns: list[str]

    def __init__(self, horizon_days: int) -> None:
        self.horizon_days = horizon_days

    def fit(self, X: pd.DataFrame, y=None) -> "_HistoryModel":
        self.params_ = BgNbdGammaGamma.fit(X)
        return self

    def fit_over_time(self, train: pd.DataFrame, target, current: pd.DataFrame):
        """Same call as models that learn from the past; this one only needs `current`."""
        return self.fit(current)

    def contributions(self, rows: pd.DataFrame, background: pd.DataFrame) -> np.ndarray:
        return shapley_values(self, rows, background)

    def _summary(self, X: pd.DataFrame) -> pd.DataFrame:
        summary = X.reindex(columns=SUMMARY_COLUMNS, fill_value=0.0).astype(float)
        # Nobody can have bought after today. Mixed rows, as used for
        # explanations, could otherwise say so.
        summary["LastRepeatAge"] = summary[["LastRepeatAge", "ObservedDays"]].min(axis=1)
        return summary

    def output(self, X: pd.DataFrame) -> np.ndarray:
        """The number this model exists to predict, one per row."""
        raise NotImplementedError


class BgNbdChurnModel(_HistoryModel):
    """Probability of no purchase within the horizon, in scikit-learn's shape."""

    feature_columns = ["RepeatDays", "LastRepeatAge", "ObservedDays"]

    def output(self, X: pd.DataFrame) -> np.ndarray:
        return self.params_.churn_probability(self._summary(X), self.horizon_days)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        churn = self.output(X)
        return np.column_stack([1.0 - churn, churn])


class BgNbdClvModel(_HistoryModel):
    """Expected revenue within the horizon."""

    feature_columns = SUMMARY_COLUMNS

    def output(self, X: pd.DataFrame) -> np.ndarray:
        return self.params_.clv(self._summary(X), self.horizon_days)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.output(X)


def shapley_values(
    model: _HistoryModel,
    rows: pd.DataFrame,
    background: pd.DataFrame,
    max_background: int = 50,
    output: Callable[[pd.DataFrame], np.ndarray] | None = None,
) -> np.ndarray:
    """Exact Shapley values, shape (rows, model.feature_columns).

    With at most four inputs every combination can be tried, so no sampling or
    approximation is needed. For each row the values add up to its prediction
    minus the average prediction over the background. `output` explains a
    transformed prediction, such as log-odds, instead.
    """
    output = output or model.output
    columns = model.feature_columns
    n = len(columns)
    x = rows[columns].to_numpy(dtype=float)
    reference = background[columns].head(max_background).to_numpy(dtype=float)

    def average_output(known: tuple[int, ...]) -> np.ndarray:
        """Mean prediction with `known` inputs from the row, the rest from the background."""
        mixed = np.tile(reference, (len(x), 1))
        for column in known:
            mixed[:, column] = np.repeat(x[:, column], len(reference))
        predicted = output(pd.DataFrame(mixed, columns=columns))
        return predicted.reshape(len(x), len(reference)).mean(axis=1)

    outputs = {
        known: average_output(known)
        for size in range(n + 1) for known in combinations(range(n), size)
    }
    values = np.zeros((len(x), n))
    for column in range(n):
        for known, without in outputs.items():
            if column in known:
                continue
            weight = factorial(len(known)) * factorial(n - len(known) - 1) / factorial(n)
            joined = tuple(sorted((*known, column)))
            values[:, column] += weight * (outputs[joined] - without)
    return values
