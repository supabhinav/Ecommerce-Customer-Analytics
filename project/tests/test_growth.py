"""Product picks and the campaign planner, on cases small enough to work out."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.campaign import Assumptions, expected_value, plan_campaign, smallest_detectable_lift
from src.product_recommender import POPULAR, SIMILAR, ProductRecommender, evaluate_at

PROJECT = Path(__file__).resolve().parents[1]
TODAY = pd.Timestamp("2011-06-01")


def _purchases(*rows: tuple[int, str, str]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["CustomerID", "StockCode", "InvoiceDate"])
    return frame.assign(InvoiceDate=pd.to_datetime(frame["InvoiceDate"]),
                        Description="Product " + frame["StockCode"])


@pytest.fixture
def history() -> pd.DataFrame:
    """Cup buyers also buy saucers; lamps are popular but unrelated."""
    pairs = [(n, code, "2011-05-01") for n in range(1, 21) for code in ("CUP", "SAUCER")]
    lamps = [(n, "LAMP", "2011-05-10") for n in range(30, 80)]
    retired = [(n, "OLD", "2010-06-01") for n in range(1, 21)]
    return _purchases(*pairs, *lamps, *retired, (99, "CUP", "2011-05-20"))


def test_suggests_what_similar_buyers_bought_and_says_why(history):
    picks = ProductRecommender.fit(history, TODAY).recommendations()
    mine = picks[picks["CustomerID"] == 99].reset_index(drop=True)
    first = mine.iloc[0]
    assert (first["StockCode"], first["Reason"]) == ("SAUCER", SIMILAR)
    assert first["ReasonProduct"] == "Product CUP"
    assert mine.iloc[1][["StockCode", "Reason"]].tolist() == ["LAMP", POPULAR]


def test_never_suggests_owned_or_retired_products(history):
    picks = ProductRecommender.fit(history, TODAY).recommendations()
    assert "OLD" not in set(picks["StockCode"])
    owned = set(zip(history["CustomerID"], history["StockCode"]))
    assert owned.isdisjoint(zip(picks["CustomerID"], picks["StockCode"]))


def test_evaluation_cannot_see_later_purchases(history):
    """The score must not improve because the answer leaked into the history."""
    later = _purchases((99, "SAUCER", "2011-06-20"), (30, "SAUCER", "2011-06-21"))
    both = pd.concat([history, later], ignore_index=True).assign(CancelledAt=pd.NaT)
    result = evaluate_at(both, TODAY, k=1).set_index("Method")
    assert result.loc["Similar products", "Customers"] == 2
    # Customer 99 is predictable from the past; customer 30's saucer is not.
    assert result.loc["Similar products", "HitRate"] == pytest.approx(0.5)
    # Best sellers offers 99 the lamp and 30 the cup, so it misses both.
    assert result.loc["Best sellers", "HitRate"] == 0


def _customers(**columns) -> pd.DataFrame:
    base = pd.DataFrame({
        "CustomerID": [1, 2, 3], "ChurnProbability": [0.8, 0.05, 0.9],
        "AverageBasketSize": [500.0, 5000.0, 400.0], "Monetary": [900.0, 90000.0, 400.0],
        "Recency": [100, 5, 700]})
    return base.assign(**columns)


def test_expected_value_by_hand():
    plan = Assumptions(contact_cost=1, discount=0.1, margin=0.4, win_back_rate=0.2)
    row = expected_value(_customers(), plan).iloc[0]
    # 0.8 x 0.2 = 16% extra orders. The discount also goes to the 20% who stay anyway.
    assert row["ExpectedCost"] == pytest.approx(1 + 50 * (0.2 + 0.16))
    assert row["ExpectedProfit"] == pytest.approx(0.16 * 500 * 0.4 - 19)


def test_skips_loyal_big_spenders_and_customers_gone_too_long():
    plan = plan_campaign(_customers(), Assumptions(win_back_rate=0.2, holdout=0.0))
    assert plan.customers["CustomerID"].tolist() == [1]
    profit = plan.strategies.set_index("Strategy")["Profit"]
    assert profit["Biggest spenders first"] < 0 < profit["This plan"]


@pytest.fixture
def many() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "CustomerID": range(500), "ChurnProbability": rng.uniform(0.6, 0.95, 500),
        "AverageBasketSize": rng.uniform(100, 900, 500), "Monetary": rng.uniform(100, 5000, 500),
        "Recency": 100})


def test_stays_in_budget_and_holds_out_a_repeatable_random_group(many):
    settings = Assumptions(budget=2000, win_back_rate=0.2)
    plan = plan_campaign(many, settings)
    assert plan.customers["ExpectedCost"].sum() <= 2000
    held = plan.customers["Group"].eq("Hold out")
    assert held.mean() == pytest.approx(0.2, abs=0.01)
    pd.testing.assert_frame_equal(plan.customers, plan_campaign(many, settings).customers)


def test_break_even_rate_really_breaks_even(many):
    settings = Assumptions(win_back_rate=0.2)
    plan = plan_campaign(many, settings)
    contacted = plan.customers[plan.customers["Group"] == "Contact"][many.columns]
    at_break_even = Assumptions(win_back_rate=plan.break_even_rate)
    assert expected_value(contacted, at_break_even)["ExpectedProfit"].sum() == \
        pytest.approx(0, abs=1e-6)


def test_detectable_lift_shrinks_with_more_customers():
    # Standard result: 400 per group at a 50% baseline detects about 9.9 points.
    assert smallest_detectable_lift(0.5, 400, 400) == pytest.approx(0.099, abs=0.001)
    assert smallest_detectable_lift(0.5, 4000, 4000) < 0.04
    assert smallest_detectable_lift(0.5, 400, 0) is None


@pytest.mark.parametrize("bad", [
    {"discount": 0.5, "margin": 0.4}, {"budget": -1}, {"contact_cost": 0}, {"holdout": 1.0}])
def test_impossible_assumptions_are_refused(bad):
    with pytest.raises(ValueError):
        Assumptions(**bad)


def _page(call: str) -> AppTest:
    script = f"""
import sys
if {str(PROJECT)!r} not in sys.path:
    sys.path.insert(0, {str(PROJECT)!r})
from pathlib import Path
import pandas as pd
from app.pages_growth import campaign_page, product_picks_page
from src.analytics_store import AnalyticsAggregates
root = Path({str(PROJECT)!r})
store = AnalyticsAggregates(root / "feature_store")
predictions = pd.read_csv(root / "models" / "customer_predictions.csv")
{call}
"""
    return AppTest.from_string(script, default_timeout=60).run()


def test_product_picks_page():
    page = _page("product_picks_page(store, lambda: [12347, 1])")
    assert not page.exception and not page.error
    assert len(page.dataframe[0].value) == 10
    page.selectbox(key="picks_customer").set_value(1).run()
    assert not page.exception and "no picks" in page.info[0].value


def test_campaign_page_responds_to_the_settings():
    page = _page("campaign_page(predictions)")
    assert not page.exception and not page.error
    before = page.metric[2].value
    page.slider(key="plan_rate").set_value(20).run()
    assert not page.exception and page.metric[2].value != before
    page.slider(key="plan_discount").set_value(45).run()
    assert "lose money" in page.error[0].value
