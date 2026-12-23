"""Open the cohort and returns pages and check what a visitor would see."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.analytics_store import AnalyticsAggregates, build_customer_analytics

PROJECT = str(Path(__file__).resolve().parents[1])


def _page(name: str, directory: Path) -> AppTest:
    script = f"""
import sys
if {PROJECT!r} not in sys.path:
    sys.path.insert(0, {PROJECT!r})
from pathlib import Path
from app.pages_analytics import {name}
from src.analytics_store import AnalyticsAggregates
{name}(AnalyticsAggregates(Path({str(directory)!r})))
"""
    return AppTest.from_string(script, default_timeout=60).run()


@pytest.fixture(scope="module")
def committed_store() -> Path:
    return Path(PROJECT) / "feature_store"


def _metrics(page: AppTest) -> dict:
    return {metric.label: metric.value for metric in page.metric}


def test_cohorts_page_shows_first_year_retention(committed_store):
    page = _page("cohorts_page", committed_store)
    assert not page.exception and not page.error
    metrics = _metrics(page)
    assert list(metrics) == [f"Buying in month {month}" for month in (1, 3, 6, 12)]
    assert all(value.endswith("%") for value in metrics.values())


def test_returns_page_filters_and_sorts_products(committed_store):
    page = _page("returns_page", committed_store)
    assert not page.exception and not page.error
    assert _metrics(page)["Return rate"].endswith("%")

    page.slider(key="returns_minimum").set_value(5000)
    page.radio(key="returns_sort").set_value("Return rate").run()
    products = page.dataframe[0].value
    assert (products["Sold"] >= 5000).all()
    assert products["RatePercent"].is_monotonic_decreasing


@pytest.mark.parametrize("name", ["cohorts_page", "returns_page"])
def test_pages_say_what_to_do_when_the_tables_are_missing(name, tmp_path):
    page = _page(name, tmp_path)
    assert not page.exception
    assert "build_feature_store" in page.error[0].value


def test_tables_are_written_and_read_back(tmp_path):
    ledger = pd.DataFrame({
        "CustomerID": [1, 1], "StockCode": ["SKU1", "SKU2"], "Description": ["A", "B"],
        "Quantity": [1, 2], "TotalAmount": [10.0, 20.0], "Country": "UK",
        "InvoiceDate": pd.to_datetime(["2011-01-05", "2011-01-31"]),
        "CancelledAt": pd.to_datetime([None, "2011-03-01"]),
    })
    build_customer_analytics(ledger, tmp_path)
    store = AnalyticsAggregates(tmp_path)
    assert store.returns_products()["StockCode"].tolist() == ["SKU2"]
    assert store.returns_monthly()["Returned"].tolist() == [20.0]
    # The only standing purchase is on 5 January, so no month is complete yet.
    assert store.cohorts().empty
    page = _page("cohorts_page", tmp_path)
    assert not page.exception and "complete month" in page.info[0].value
