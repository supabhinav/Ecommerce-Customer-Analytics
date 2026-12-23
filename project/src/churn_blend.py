"""Churn model that averages BG/NBD with a logistic regression.

The two make different mistakes: BG/NBD reasons about each customer's own rhythm,
the regression learns from recent behaviour across all customers. Averaged in
log-odds, they rank customers better than either does alone.

BG/NBD's output is deliberately not fed to the regression as an input. Its values
shift from one period to the next, and doing so made validation scores worse.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.baselines import BgNbdChurnModel, shapley_values


def _log_odds(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability, 1e-4, 1.0 - 1e-4)
    return np.log(clipped / (1.0 - clipped))


def _log_scale(rows: pd.DataFrame) -> np.ndarray:
    """Counts, days and spend are long-tailed; logs keep large customers in range."""
    return np.log1p(rows.to_numpy(dtype=float).clip(min=0.0))


class BgNbdLogisticBlend:
    """Average of BG/NBD and logistic regression, in scikit-learn's shape."""

    def __init__(self, horizon_days: int, behaviour_features: list[str], C: float = 0.01) -> None:
        self.horizon_days = horizon_days
        self.behaviour_features = list(behaviour_features)
        self.C = C

    @property
    def feature_columns(self) -> list[str]:
        timing = BgNbdChurnModel.feature_columns
        return timing + [f for f in self.behaviour_features if f not in timing]

    def fit_over_time(
        self, train: pd.DataFrame, target: pd.Series, current: pd.DataFrame
    ) -> "BgNbdLogisticBlend":
        """BG/NBD learns from the customers being scored, the regression from the past."""
        self.timing_ = BgNbdChurnModel(self.horizon_days).fit(current)
        self.scaler_ = StandardScaler()
        scaled = self.scaler_.fit_transform(_log_scale(train[self.behaviour_features]))
        self.logistic_ = LogisticRegression(C=self.C, max_iter=1000)
        self.logistic_.fit(scaled, np.asarray(target))
        return self

    def _scaled(self, rows: pd.DataFrame) -> np.ndarray:
        return self.scaler_.transform(_log_scale(rows[self.behaviour_features]))

    def log_odds(self, rows: pd.DataFrame) -> np.ndarray:
        timing = _log_odds(self.timing_.output(rows))
        return (timing + self.logistic_.decision_function(self._scaled(rows))) / 2.0

    def output(self, rows: pd.DataFrame) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.log_odds(rows)))

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        churn = self.output(rows)
        return np.column_stack([1.0 - churn, churn])

    def contributions(self, rows: pd.DataFrame, background: pd.DataFrame) -> np.ndarray:
        """Exact Shapley values in log-odds, one column per entry of `feature_columns`.

        The blend is a sum in log-odds, so its Shapley values are the sum of the
        two halves' values.
        """
        background = background.head(50)
        values = pd.DataFrame(0.0, index=range(len(rows)), columns=self.feature_columns)
        values[self.timing_.feature_columns] += shapley_values(
            self.timing_, rows, background, output=lambda x: _log_odds(self.timing_.output(x))
        ) / 2.0
        distance = self._scaled(rows) - self._scaled(background).mean(axis=0)
        values[self.behaviour_features] += distance * self.logistic_.coef_[0] / 2.0
        return values.to_numpy()
