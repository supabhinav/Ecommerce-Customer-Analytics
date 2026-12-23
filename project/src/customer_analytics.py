"""Cohort retention and returns analysis.

Pure calculations on transactions, with no plotting or file access, so every
number on the dashboard can be checked by hand in a test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Cancelled within a day of buying: usually a mistyped or abandoned order, not
# goods coming back. Kept apart because a few of these are enormous.
CORRECTION_DAYS = 1.0

_TIMING_EDGES = [-np.inf, CORRECTION_DAYS, 7, 30, 90, np.inf]
_TIMING_LABELS = ["Within a day", "2-7 days", "8-30 days", "31-90 days", "Over 90 days"]


def _last_complete_month(dates: pd.Series) -> pd.Period:
    """The newest month whose final day is in the data."""
    newest = dates.max()
    month = newest.to_period("M")
    return month if newest.normalize() == month.end_time.normalize() else month - 1


def cohort_table(transactions: pd.DataFrame) -> pd.DataFrame:
    """Follow each month's new customers through the months after they joined.

    One row per cohort and month since joining, including months in which nobody
    bought. An unfinished final month is left out, because it would look like a
    sudden drop. `ExistingCustomers` marks the first cohort: the data starts
    there, so it mixes new customers with ones who had been buying for years.
    """
    data = pd.DataFrame({
        "CustomerID": transactions["CustomerID"],
        "Month": transactions["InvoiceDate"].dt.to_period("M"),
        "Revenue": transactions["TotalAmount"],
    })
    first_month = data["Month"].min()
    data["Cohort"] = data.groupby("CustomerID")["Month"].transform("min")
    last_month = _last_complete_month(transactions["InvoiceDate"])
    data = data[data["Month"] <= last_month]

    active = data.groupby(["Cohort", "Month"]).agg(
        Customers=("CustomerID", "nunique"), Revenue=("Revenue", "sum")
    )
    sizes = data.groupby("Cohort")["CustomerID"].nunique()

    rows = [
        (cohort, month, (month - cohort).n)
        for cohort in sizes.index
        for month in pd.period_range(cohort, last_month, freq="M")
    ]
    table = pd.DataFrame(rows, columns=["Cohort", "Month", "MonthsSince"])
    for column in ("Cohort", "Month"):  # keeps its type when no month is complete
        table[column] = pd.PeriodIndex(table[column], freq="M")
    table = table.merge(active.reset_index(), on=["Cohort", "Month"], how="left")
    table[["Customers", "Revenue"]] = table[["Customers", "Revenue"]].fillna(0)
    table["Customers"] = table["Customers"].astype(int)
    table["CohortSize"] = table["Cohort"].map(sizes).astype(int)
    table["Retention"] = table["Customers"] / table["CohortSize"]
    table["RevenueToDate"] = table.groupby("Cohort")["Revenue"].cumsum()
    table["ExistingCustomers"] = table["Cohort"] == first_month
    table["Cohort"] = table["Cohort"].dt.to_timestamp()
    return table.drop(columns="Month")


def retention_curve(cohorts: pd.DataFrame, min_cohorts: int = 3) -> pd.DataFrame:
    """Average retention and spend per customer by months since joining.

    Larger cohorts count for more. A month is averaged only over cohorts old
    enough to have reached it, and dropped when fewer than `min_cohorts` have.
    The first cohort is excluded because its customers were not all new.
    """
    new = cohorts[~cohorts["ExistingCustomers"]]
    totals = new.groupby("MonthsSince", as_index=False).agg(
        Cohorts=("Cohort", "nunique"),
        Customers=("Customers", "sum"),
        CohortSize=("CohortSize", "sum"),
        RevenueToDate=("RevenueToDate", "sum"),
    )
    totals["Retention"] = totals["Customers"] / totals["CohortSize"]
    totals["SpendPerCustomer"] = totals["RevenueToDate"] / totals["CohortSize"]
    return totals[totals["Cohorts"] >= min_cohorts].reset_index(drop=True)


def _with_return_kind(ledger: pd.DataFrame) -> pd.DataFrame:
    """Add each row's amount as sold, corrected within a day, or returned later."""
    days = (ledger["CancelledAt"] - ledger["InvoiceDate"]).dt.total_seconds() / 86400.0
    cancelled = ledger["CancelledAt"].notna()
    returned = cancelled & (days > CORRECTION_DAYS)
    return ledger.assign(
        DaysToCancel=days,
        Corrected=ledger["TotalAmount"].where(cancelled & ~returned, 0.0),
        Returned=ledger["TotalAmount"].where(returned, 0.0),
        ReturnedUnits=ledger["Quantity"].where(returned, 0.0),
    )


def _add_rate(table: pd.DataFrame) -> pd.DataFrame:
    """Return rate on what was really sold: corrected orders are not sales."""
    sold = table["Gross"] - table["Corrected"]
    return table.assign(
        Sold=sold, ReturnRate=(table["Returned"] / sold.where(sold > 0)).fillna(0.0)
    ).drop(columns="Gross")


def returns_by_month(ledger: pd.DataFrame) -> pd.DataFrame:
    """Sales, corrections and returns by the month the goods were bought."""
    data = _with_return_kind(ledger)
    data["InvoiceMonth"] = data["InvoiceDate"].dt.to_period("M").dt.to_timestamp()
    return _add_rate(data.groupby("InvoiceMonth", as_index=False).agg(
        Gross=("TotalAmount", "sum"),
        Corrected=("Corrected", "sum"),
        Returned=("Returned", "sum"),
    ))


def returns_by_product(ledger: pd.DataFrame) -> pd.DataFrame:
    """Products with at least one return, largest returned value first."""
    data = _with_return_kind(ledger).sort_values("InvoiceDate", kind="stable")
    table = data.groupby("StockCode", as_index=False).agg(
        # Descriptions get reworded over time; show the current one.
        Description=("Description", "last"),
        Gross=("TotalAmount", "sum"),
        Corrected=("Corrected", "sum"),
        Returned=("Returned", "sum"),
        ReturnedUnits=("ReturnedUnits", "sum"),
    )
    returning = data[data["Returned"] > 0].groupby("StockCode")["CustomerID"].nunique()
    table["ReturningCustomers"] = table["StockCode"].map(returning).fillna(0).astype(int)
    table = _add_rate(table)
    return (
        table[table["Returned"] > 0]
        .sort_values("Returned", ascending=False).reset_index(drop=True)
    )


def returns_by_customer(ledger: pd.DataFrame) -> pd.DataFrame:
    """Customers with at least one return, largest returned value first."""
    table = _add_rate(
        _with_return_kind(ledger).groupby("CustomerID", as_index=False).agg(
            Country=("Country", "last"),
            Gross=("TotalAmount", "sum"),
            Corrected=("Corrected", "sum"),
            Returned=("Returned", "sum"),
            ReturnedUnits=("ReturnedUnits", "sum"),
        )
    )
    return (
        table[table["Returned"] > 0]
        .sort_values("Returned", ascending=False).reset_index(drop=True)
    )


def cancellation_timing(ledger: pd.DataFrame) -> pd.DataFrame:
    """Cancelled value by how long after the purchase it was cancelled."""
    data = _with_return_kind(ledger)
    data = data[data["CancelledAt"].notna()]
    buckets = pd.cut(data["DaysToCancel"], _TIMING_EDGES, labels=_TIMING_LABELS)
    totals = data.groupby(buckets, observed=False)["TotalAmount"].agg(["sum", "size"])
    return pd.DataFrame({
        "Timing": _TIMING_LABELS,
        "Cancelled": totals["sum"].to_numpy(dtype=float),
        "Lines": totals["size"].to_numpy(dtype=int),
    })
