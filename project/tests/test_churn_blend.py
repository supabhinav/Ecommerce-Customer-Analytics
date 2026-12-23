"""The churn blend: an average of two models, with explanations that add up."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.baselines import BgNbdChurnModel
from src.churn_blend import BgNbdLogisticBlend


@pytest.fixture(scope="module")
def fitted():
    rng = np.random.default_rng(4)
    n = 800
    observed = rng.uniform(60, 600, n)
    repeat = rng.poisson(2, n).astype(float)
    rows = pd.DataFrame({
        "RepeatDays": repeat,
        "LastRepeatAge": np.where(repeat > 0, observed * rng.uniform(0.2, 1, n), 0.0),
        "ObservedDays": observed,
        "RepeatSpend": np.where(repeat > 0, rng.gamma(3, 40, n), 0.0),
        "Orders90": rng.poisson(1.5, n).astype(float),
        "Spend90": rng.gamma(2, 50, n),
    })
    churned = pd.Series((rng.uniform(size=n) < 1 / (1 + rows["Orders90"])).astype(int))
    model = BgNbdLogisticBlend(90, ["Orders90", "Spend90"])
    return model.fit_over_time(rows, churned, rows), rows


def test_blend_lies_between_its_two_parts(fitted):
    model, rows = fitted
    timing = BgNbdChurnModel(90).fit(rows).output(rows)
    regression = model.logistic_.predict_proba(model._scaled(rows))[:, 1]
    blended = model.predict_proba(rows)[:, 1]

    assert (blended >= np.minimum(timing, regression) - 1e-4).all()
    assert (blended <= np.maximum(timing, regression) + 1e-4).all()


def test_contributions_add_up_to_the_prediction(fitted):
    model, rows = fitted
    explained, background = rows.iloc[:20], rows.iloc[100:150]
    total = model.contributions(explained, background).sum(axis=1)

    np.testing.assert_allclose(
        total, model.log_odds(explained) - model.log_odds(background).mean(), atol=1e-8
    )


def test_only_the_declared_columns_are_needed(fitted):
    model, rows = fitted
    np.testing.assert_allclose(
        model.output(rows[model.feature_columns]), model.output(rows)
    )
