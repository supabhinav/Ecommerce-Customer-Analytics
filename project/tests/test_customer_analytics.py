"""Cohort and returns tables, checked against numbers worked out by hand."""

from __future__ import annotations

import pandas as pd
import pytest

from src.customer_analytics import (
    cancellation_timing,
    cohort_table,
    retention_curve,
    returns_by_customer,
    returns_by_month,
    returns_by_product,
)


def _purchases(rows: list[tuple[int, str, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["CustomerID", "InvoiceDate", "TotalAmount"])
    return frame.assign(InvoiceDate=pd.to_datetime(frame["InvoiceDate"]))


@pytest.fixture
def purchases() -> pd.DataFrame:
    return _purchases([
        (1, "2011-01-05", 10), (1, "2011-02-10", 20), (1, "2011-04-01", 30),
        (2, "2011-02-03", 40), (2, "2011-02-20", 5), (2, "2011-04-30", 60),
        (3, "2011-02-14", 50),
        # An unfinished May, with one customer who joins in it.
        (1, "2011-05-02", 99), (4, "2011-05-03", 99),
    ])


def test_cohorts_follow_customers_from_their_first_month(purchases):
    table = cohort_table(purchases).set_index(["Cohort", "MonthsSince"])
    february = table.loc[pd.Timestamp("2011-02-01")]

    assert february["CohortSize"].unique().tolist() == [2]
    assert february["Customers"].tolist() == [2, 0, 1]  # nobody bought in March
    assert february["Retention"].tolist() == [1.0, 0.0, 0.5]
    assert february["RevenueToDate"].tolist() == [95, 95, 155]


def test_an_unfinished_month_is_left_out(purchases):
    table = cohort_table(purchases)
    assert table["Cohort"].max() == pd.Timestamp("2011-02-01")
    assert table["Revenue"].sum() == purchases["TotalAmount"].sum() - 2 * 99


def test_only_the_first_cohort_is_marked_as_existing_customers(purchases):
    marked = cohort_table(purchases).query("ExistingCustomers")["Cohort"].unique()
    assert list(marked) == [pd.Timestamp("2011-01-01")]


def test_curve_weights_by_size_and_ignores_cohorts_too_young_to_count():
    rows = [(0, "2011-01-31", 1.0)]
    rows += [(c, "2011-02-10", 1.0) for c in (1, 2, 3)] + [(1, "2011-03-10", 3.0)]
    rows += [(4, "2011-03-10", 1.0), (4, "2011-04-30", 3.0)]
    curve = retention_curve(cohort_table(_purchases(rows)), min_cohorts=2)

    # Month 1: one of three February customers and the one March customer.
    # Month 2 has only been reached by February, so it is dropped.
    assert curve["MonthsSince"].tolist() == [0, 1]
    assert curve["Retention"].tolist() == [1.0, 0.5]
    assert curve["SpendPerCustomer"].tolist() == [1.0, 2.5]


@pytest.fixture
def ledger() -> pd.DataFrame:
    rows = [
        # customer, code, description, quantity, amount, bought, cancelled
        (1, "SKU1", "OLD NAME", 10, 100.0, "2011-01-05 10:00", None),
        (1, "SKU1", "OLD NAME", 5, 50.0, "2011-01-05 10:00", "2011-02-20 09:00"),
        (2, "SKU1", "NEW NAME", 10, 100.0, "2011-02-01 10:00", None),
        (2, "SKU2", "TYPO", 9000, 9000.0, "2011-02-01 10:00", "2011-02-01 10:12"),
        (2, "SKU3", "MUG", 1, 20.0, "2011-02-01 10:00", "2011-02-04 10:00"),
    ]
    frame = pd.DataFrame(rows, columns=[
        "CustomerID", "StockCode", "Description", "Quantity", "TotalAmount",
        "InvoiceDate", "CancelledAt",
    ])
    return frame.assign(
        InvoiceDate=pd.to_datetime(frame["InvoiceDate"]),
        CancelledAt=pd.to_datetime(frame["CancelledAt"]),
        Country="UK",
    )


def test_returns_count_in_the_month_of_purchase_without_corrections(ledger):
    table = returns_by_month(ledger)
    assert table["Sold"].tolist() == [150, 120]
    assert table["Returned"].tolist() == [50, 20]
    assert table["Corrected"].tolist() == [0, 9000]
    assert table["ReturnRate"].tolist() == pytest.approx([50 / 150, 20 / 120])


def test_products_show_the_latest_name_and_skip_corrections(ledger):
    table = returns_by_product(ledger).set_index("StockCode")
    assert table.index.tolist() == ["SKU1", "SKU3"]
    assert table.loc["SKU1", "Description"] == "NEW NAME"
    assert table.loc["SKU1", "ReturnRate"] == pytest.approx(50 / 250)
    assert table.loc["SKU1", ["ReturnedUnits", "ReturningCustomers"]].tolist() == [5, 1]


def test_views_of_the_same_returns_agree(ledger):
    returned = returns_by_month(ledger)["Returned"].sum()
    corrected = returns_by_month(ledger)["Corrected"].sum()
    timing = cancellation_timing(ledger)

    assert returns_by_product(ledger)["Returned"].sum() == returned
    assert returns_by_customer(ledger)["Returned"].sum() == returned
    assert timing["Cancelled"].tolist() == [corrected, 20, 0, 50, 0]
    assert timing["Lines"].tolist() == [1, 1, 0, 1, 0]


def test_no_cancellations_at_all(ledger):
    clean = ledger[ledger["CancelledAt"].isna()]
    assert returns_by_month(clean)["ReturnRate"].tolist() == [0.0, 0.0]
    assert returns_by_product(clean).empty and returns_by_customer(clean).empty
    assert cancellation_timing(clean)["Cancelled"].sum() == 0
