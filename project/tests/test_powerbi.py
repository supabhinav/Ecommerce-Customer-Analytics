"""The Power BI tables hold the same figures as the app."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from export_powerbi import build_tables

DATA = ROOT / "powerbi" / "data"
MODEL = ROOT / "powerbi" / "CustomerAnalytics.SemanticModel" / "definition" / "tables"


@pytest.fixture(scope="module")
def tables() -> dict[str, pd.DataFrame]:
    return {name: pd.read_csv(DATA / f"{name}.csv") for name in ("months", "customers", "sales")}


def test_tables_join_without_losing_or_repeating_rows(tables):
    assert tables["customers"]["CustomerID"].is_unique and tables["months"]["Month"].is_unique
    assert set(tables["sales"]["CustomerID"]) == set(tables["customers"]["CustomerID"])
    assert set(tables["sales"]["Month"]) == set(tables["months"]["Month"])


def test_export_is_up_to_date_with_the_app(tables):
    store = ROOT / "project" / "feature_store"
    kpis = pd.read_parquet(store / "kpis.parquet").iloc[0]
    # Each row is rounded to a penny, so allow half a penny a row.
    assert tables["sales"]["Revenue"].sum() == pytest.approx(
        kpis["total_revenue"], abs=0.005 * len(tables["sales"]))
    predictions = pd.read_csv(ROOT / "project" / "models" / "customer_predictions.csv")
    customers = tables["customers"].merge(predictions, on="CustomerID")
    assert len(customers) == len(predictions)
    assert (customers["ChurnProbability_x"] - customers["ChurnProbability_y"]).abs().max() < 1e-4
    assert (customers["Segment"] == customers["ClusterLabel"]).all()


def test_movement_and_the_unfinished_month():
    months = pd.date_range("2009-12-01", "2011-12-01", freq="MS")
    rows = [(1, "2010-05-01", 10.0), (1, "2011-05-01", 4.0), (2, "2010-05-01", 5.0),
            (3, "2011-05-01", 7.0), (4, "2010-05-01", 1.0), (4, "2011-11-01", 2.0),
            (5, "2011-12-01", 9.0)] + [(1, f"{month:%Y-%m-%d}", 0.0) for month in months]
    sales = pd.DataFrame(rows, columns=["CustomerID", "InvoiceMonth", "Revenue"]).assign(Orders=1)
    sales["InvoiceMonth"] = pd.to_datetime(sales["InvoiceMonth"])
    ids = [1, 2, 3, 4, 5]
    built = build_tables(
        sales, pd.DataFrame({"CustomerID": ids, "Country": "France"}),
        pd.DataFrame({"CustomerID": ids, "ClusterLabel": "A", "PredictedCLV": 1.0,
                      "ChurnProbability": [0.7, 0.71, 0, 0, 0]}), pd.Timestamp("2011-12-09 12:50"))
    assert built["months"]["Period"].tolist() == ["Last year"] * 12 + ["This year"] * 12 + ["Incomplete"]
    assert built["months"].set_index("MonthName")["MonthOrder"]["Nov"].tolist() == [12, 12]
    assert built["customers"]["Movement"].tolist() == [
        "Stayed, spent less", "Stopped buying", "New this year", "Stayed, spent more",
        "Not in either year"]
    assert built["customers"]["Risk"].tolist()[:2] == ["Lower", "High"]


def test_every_model_column_exists_in_the_data(tables):
    for name, table in tables.items():
        text = (MODEL / f"{name.title()}.tmdl").read_text(encoding="utf-8")
        assert re.findall(r"sourceColumn: (\w+)", text) == list(table.columns)
