"""BG/NBD and Gamma-Gamma checked against data simulated from their own assumptions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.baselines import (
    SUMMARY_COLUMNS,
    BgNbdChurnModel,
    BgNbdClvModel,
    BgNbdGammaGamma,
    purchase_summary,
    shapley_values,
)
from src.feature_engineering import BEHAVIOUR_COLUMNS, build_customer_aggregates
from src.what_if import apply_rfm_changes

TRUTH = BgNbdGammaGamma(r=0.8, alpha=40.0, a=0.8, b=3.0, p=4.0, q=5.0, v=100.0)
HORIZON = 90.0


@pytest.fixture(scope="module")
def simulated():
    """Customers who buy at random and may leave after any repeat purchase."""
    rng = np.random.default_rng(7)
    rows = []
    for _ in range(12000):
        observed = rng.uniform(100, 600)
        rate = rng.gamma(TRUTH.r, 1 / TRUTH.alpha)
        leave = rng.beta(TRUTH.a, TRUTH.b)
        time, count, last, future = 0.0, 0, 0.0, 0
        while True:
            time += rng.exponential(1 / rate)
            if time > observed + HORIZON:
                break
            if time <= observed:
                count, last = count + 1, time
            else:
                future += 1
            if rng.random() < leave:
                break
        spend = 0.0
        if count:
            spend = rng.gamma(TRUTH.p * count, 1 / (rng.gamma(TRUTH.q, 1 / TRUTH.v) * count))
        rows.append((count, last, observed, spend, future))
    return pd.DataFrame(
        rows, columns=["RepeatDays", "LastRepeatAge", "ObservedDays", "RepeatSpend", "Future"]
    )


def test_formulas_match_the_simulation(simulated):
    """With the true parameters, predictions must equal simulated averages."""
    churned = (simulated["Future"] == 0).mean()
    assert TRUTH.churn_probability(simulated, HORIZON).mean() == pytest.approx(churned, abs=0.015)
    assert TRUTH.expected_purchases(simulated, HORIZON).mean() == pytest.approx(
        simulated["Future"].mean(), rel=0.05
    )


def test_formulas_hold_for_frequent_buyers(simulated):
    frequent = simulated[simulated["RepeatDays"] >= 5]
    assert TRUTH.expected_purchases(frequent, HORIZON).mean() == pytest.approx(
        frequent["Future"].mean(), rel=0.08
    )


def test_fit_recovers_calibrated_predictions(simulated):
    fitted = BgNbdGammaGamma.fit(simulated)
    assert fitted.churn_probability(simulated, HORIZON).mean() == pytest.approx(
        (simulated["Future"] == 0).mean(), abs=0.02
    )
    true_mean_spend = TRUTH.p * TRUTH.v / (TRUTH.q - 1)
    assert fitted.p * fitted.v / (fitted.q - 1) == pytest.approx(true_mean_spend, rel=0.1)


def test_extreme_customers_give_finite_predictions():
    extreme = pd.DataFrame({
        "RepeatDays": [0.0, 300.0, 300.0], "LastRepeatAge": [0.0, 700.0, 300.0],
        "ObservedDays": [0.0, 700.0, 700.0], "RepeatSpend": [0.0, 5e4, 5e4],
    })
    clv = TRUTH.clv(extreme, HORIZON)
    assert np.isfinite(clv).all() and (clv >= 0).all()
    assert clv[1] > clv[2], "a buyer silent for 400 days must be worth less"


def test_purchase_summary_from_hand_checked_values():
    history = pd.DataFrame({
        "CustomerID": [1, 1, 1, 1, 2],
        "InvoiceDate": pd.to_datetime([
            "2011-01-01 09:00", "2011-01-01 15:00", "2011-01-11", "2011-01-21", "2011-01-05",
        ], format="ISO8601"),
        "TotalAmount": [5.0, 5.0, 20.0, 40.0, 7.0],
    })
    summary = purchase_summary(history, pd.Timestamp("2011-01-31 12:00")).set_index("CustomerID")

    assert summary.loc[1].tolist() == [2.0, 20.0, 30.0, 30.0]
    assert summary.loc[2].tolist() == [0.0, 0.0, 26.0, 0.0]


# --- the deployable models ---------------------------------------------------


@pytest.mark.parametrize("model_class", [BgNbdChurnModel, BgNbdClvModel])
def test_shapley_values_add_up_to_the_prediction(simulated, model_class):
    model = model_class(90).fit(simulated)
    rows, background = simulated.iloc[:30], simulated.iloc[100:150]

    values = shapley_values(model, rows, background)
    np.testing.assert_allclose(
        values.sum(axis=1), model.output(rows) - model.output(background).mean(), atol=1e-8
    )


def test_churn_model_has_the_scikit_learn_shape(simulated):
    model = BgNbdChurnModel(90).fit(simulated)
    probabilities = model.predict_proba(simulated[model.feature_columns])

    assert probabilities.shape == (len(simulated), 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def _customer(**changes) -> pd.Series:
    return pd.Series({
        "Recency": 31.0, "Frequency": 4.0, "Monetary": 400.0, "AvgInterPurchaseDays": 50.0,
        "RepeatDays": 3.0, "LastRepeatAge": 150.0, "ObservedDays": 180.0, "RepeatSpend": 100.0,
        **changes,
    })


def _what_if(customer: pd.Series, **overrides) -> pd.DataFrame:
    changed = {**customer, **overrides, **apply_rfm_changes(customer, overrides)}
    return pd.DataFrame([changed])[SUMMARY_COLUMNS]


def test_unchanged_sliders_leave_the_inputs_alone():
    customer = _customer()
    same = _what_if(customer, Recency=31.0, Frequency=4.0, Monetary=400.0)
    assert same.iloc[0].to_dict() == customer[SUMMARY_COLUMNS].to_dict()


def test_what_if_moves_predictions_the_expected_way():
    customer = _customer()
    base = _what_if(customer)

    longer = _what_if(customer, Recency=231.0)
    assert longer["ObservedDays"].iloc[0] == 380.0
    assert TRUTH.churn_probability(longer, 90) > TRUTH.churn_probability(base, 90)

    richer = _what_if(customer, Monetary=800.0)
    assert richer["RepeatSpend"].iloc[0] == pytest.approx(200.0)
    assert TRUTH.clv(richer, 90) > TRUTH.clv(base, 90)


def test_what_if_handles_one_time_buyers_in_both_directions():
    once = _customer(Frequency=1.0, Monetary=100.0, RepeatDays=0.0, LastRepeatAge=0.0,
                     ObservedDays=30.0, RepeatSpend=0.0, AvgInterPurchaseDays=31.0)
    more = _what_if(once, Frequency=3.0, Monetary=300.0).iloc[0]
    assert more.to_dict() == {
        "RepeatDays": 2.0, "LastRepeatAge": 62.0, "ObservedDays": 92.0, "RepeatSpend": 100.0,
    }

    fewer = _what_if(_customer(), Frequency=1.0).iloc[0]
    assert fewer.to_dict() == {
        "RepeatDays": 0.0, "LastRepeatAge": 0.0, "ObservedDays": 30.0, "RepeatSpend": 0.0,
    }


def test_what_if_ignores_stores_built_before_these_inputs_existed():
    assert apply_rfm_changes(pd.Series({"Recency": 1.0}), {"Recency": 5.0}) == {}


def test_what_if_moves_recent_activity_too():
    history = pd.DataFrame({
        "CustomerID": 1, "Invoice": list("abcd"), "TotalAmount": [50.0, 60.0, 70.0, 80.0],
        "Country": "UK",
        "InvoiceDate": pd.to_datetime(["2011-01-01", "2011-03-01", "2011-05-01", "2011-06-20"]),
    })
    customer = build_customer_aggregates(history, pd.Timestamp("2011-07-01")).iloc[0]
    recency = customer["Recency"]

    same = apply_rfm_changes(customer, {"Recency": recency})
    for column in BEHAVIOUR_COLUMNS:
        assert same[column] == pytest.approx(customer[column]), column

    # 100 quiet days later must match features built from the same orders then.
    later = apply_rfm_changes(customer, {"Recency": recency + 100})
    actual = build_customer_aggregates(history, pd.Timestamp("2011-10-09")).iloc[0]
    for column in ("Orders30", "Orders90", "DecayedOrders", "SilenceRatio", "SilenceMax"):
        assert later[column] == pytest.approx(actual[column]), column

    doubled = apply_rfm_changes(customer, {"Frequency": 8.0})
    assert doubled["Orders180"] == 2 * customer["Orders180"]
    assert doubled["GapMedian"] == customer["GapMedian"] / 2
