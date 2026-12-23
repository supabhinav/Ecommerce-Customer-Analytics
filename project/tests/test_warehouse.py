"""The SQL must agree with the separate pandas calculations, on every database."""

from __future__ import annotations

import os
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import warehouse
from src.customer_analytics import cohort_table, returns_by_product
from src.data_preprocessing import net_transactions

PROJECT = Path(__file__).resolve().parents[1]
POSTGRES = os.environ.get("TEST_DATABASE_URL")
DATABASES = ["sqlite", pytest.param("postgres", marks=pytest.mark.skipif(
    not POSTGRES, reason="TEST_DATABASE_URL is not set"))]


@pytest.fixture(scope="module")
def ledger() -> pd.DataFrame:
    """Two years of random orders, some returned and some corrected the same day."""
    rng = np.random.default_rng(5)
    orders = 900
    days = np.sort(rng.integers(0, 730, orders))
    placed = pd.Timestamp("2009-12-01 09:00") + pd.to_timedelta(days, unit="D")
    rows = pd.DataFrame({
        "Invoice": [f"I{n}" for n in range(orders)], "InvoiceDate": placed,
        "CustomerID": rng.integers(1, 80, orders)}).loc[lambda f: f.index.repeat(3)]
    rows = rows.reset_index(drop=True)
    rows["StockCode"] = [f"P{n}" for n in rng.integers(0, 25, len(rows))]
    rows["Description"] = "Product " + rows["StockCode"]
    rows["Quantity"] = rng.integers(1, 20, len(rows)).astype(float)
    rows["TotalAmount"] = rows["Quantity"] * rng.uniform(1, 9, len(rows)).round(2)
    rows["Country"] = np.where(rows["CustomerID"] % 5 == 0, "France", "United Kingdom")
    fate = rng.random(len(rows))
    wait = np.where(fate < 0.03, 0.5, np.where(fate < 0.1, 12.0, np.nan))
    rows["CancelledAt"] = rows["InvoiceDate"] + pd.to_timedelta(wait, unit="D")
    return rows


@pytest.fixture(scope="module", params=DATABASES)
def database(request, ledger):
    with closing(warehouse.connect(POSTGRES if request.param == "postgres" else None)) as db:
        warehouse.build(db, ledger)
        yield db


@pytest.fixture(scope="module")
def answers(database) -> dict[str, pd.DataFrame]:
    return warehouse.run_reports(database)


def test_monthly_revenue_matches_pandas(answers, ledger):
    net = net_transactions(ledger)
    monthly = net.groupby(net["InvoiceDate"].dt.strftime("%Y-%m-01")).agg(
        revenue=("TotalAmount", "sum"), orders=("Invoice", "nunique"),
        customers=("CustomerID", "nunique"))
    table = answers["monthly_growth"].set_index("month")
    complete = monthly.loc[table.index]
    assert len(table) >= 23
    for column in monthly:
        np.testing.assert_allclose(table[column], complete[column])
    expected = complete["revenue"].iloc[12] / complete["revenue"].iloc[0] - 1
    assert table["growth_on_last_year"].iloc[12] == pytest.approx(expected)


def test_cohorts_match_the_dashboard(answers, ledger):
    expected = cohort_table(net_transactions(ledger))
    expected = expected[expected["Customers"] > 0].reset_index(drop=True)
    table = answers["cohort_retention"]
    assert len(table) == len(expected)
    for sql, pandas in (("customers", "Customers"), ("cohort_size", "CohortSize"),
                        ("retention", "Retention"), ("revenue_to_date", "RevenueToDate")):
        np.testing.assert_allclose(table[sql], expected[pandas])


def test_returns_match_the_dashboard(answers, ledger):
    expected = returns_by_product(ledger).set_index("Description")
    table = answers["returns"].set_index("product")
    expected = expected.loc[table.index]
    for sql, pandas in (("sold", "Sold"), ("returned", "Returned"), ("return_rate", "ReturnRate"),
                        ("customers_returning", "ReturningCustomers")):
        np.testing.assert_allclose(table[sql], expected[pandas])


def test_next_order_matches_pandas(answers, ledger):
    orders = net_transactions(ledger).groupby("Invoice", sort=False).agg(
        CustomerID=("CustomerID", "first"), Day=("InvoiceDate", "first"))
    orders["Gap"] = orders.groupby("CustomerID")["Day"].diff().dt.days
    number = orders.groupby("CustomerID").cumcount() + 1
    table = answers["next_order"]
    counts = number.value_counts()
    np.testing.assert_allclose(table["share_ordering_again"].iloc[0], counts[2] / counts[1])
    np.testing.assert_allclose(
        table["median_days_to_next"].iloc[0], orders.loc[number == 2, "Gap"].median())


def test_shares_and_movements_add_up(answers):
    bridge, growth = answers["revenue_bridge"], answers["monthly_growth"]
    assert bridge["this_year"].sum() == pytest.approx(growth["revenue"].iloc[-12:].sum())
    assert answers["customer_concentration"]["running_share"].iloc[-1] == pytest.approx(1)
    assert answers["product_classes"]["share_of_products"].sum() == pytest.approx(1)


def test_every_check_can_fail(database):
    """A check that cannot fail protects nothing."""
    damage = {
        "order_totals_match_source": "UPDATE fact_orders SET net_amount = net_amount + 5",
        "amounts_are_sensible": "UPDATE fact_order_lines SET net_amount = -1",
        "order_numbers_have_no_gaps": "UPDATE fact_orders SET order_number = order_number + 1",
        "no_orphan_lines": None,
    }
    checks = {path.stem: path for path in (warehouse.SQL_DIR / "checks").glob("*.sql")}
    assert set(damage) == set(checks)
    for name, sql in damage.items():
        if sql is None:  # Enforced by foreign keys on Postgres.
            continue
        database.execute(sql)
        assert len(warehouse._query(database, checks[name].read_text(encoding="utf-8")))
        database.rollback()


def test_a_failed_check_stops_the_build(ledger):
    bad = ledger.copy()
    bad.loc[0, ["TotalAmount", "CancelledAt"]] = [-50.0, pd.NaT]
    with closing(warehouse.connect()) as db, pytest.raises(ValueError, match="amounts_are"):
        warehouse.build(db, bad)


def test_too_little_data_is_not_an_error(ledger, tmp_path):
    warehouse.build_reports(ledger.head(6), tmp_path)
    assert set(warehouse.read_reports(tmp_path)) == {r.name for r in warehouse.load_reports()}


def test_page_shows_every_report():
    script = f"""
import sys
if {str(PROJECT)!r} not in sys.path:
    sys.path.insert(0, {str(PROJECT)!r})
from pathlib import Path
from app.sql_page import sql_reports_page
sql_reports_page(Path({str(PROJECT)!r}) / "feature_store")
"""
    page = AppTest.from_string(script, default_timeout=60).run()
    for report in warehouse.load_reports():
        page.selectbox(key="sql_question").select(report.question).run()
        assert not page.exception and not page.error and not page.warning
        assert page.subheader[0].value == report.title and len(page.dataframe[0].value)
        assert "SELECT" in page.code[0].value
