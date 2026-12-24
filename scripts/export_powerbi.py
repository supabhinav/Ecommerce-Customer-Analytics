"""Write the three small tables behind the Power BI dashboard.

Usage: python scripts/export_powerbi.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STORE, MODELS = ROOT / "project" / "feature_store", ROOT / "project" / "models"
HIGH_RISK = 0.7  # The same line as the Executive Dashboard page.


def build_tables(
    sales: pd.DataFrame, features: pd.DataFrame, predictions: pd.DataFrame, data_end: pd.Timestamp,
) -> dict[str, pd.DataFrame]:
    """Months, customers and sales, joined on CustomerID and Month."""
    months = pd.DataFrame({"Month": np.sort(sales["InvoiceMonth"].unique())})
    # The last month counts only if the data reaches its final day.
    complete = months["Month"] + pd.offsets.MonthEnd(0) <= data_end.normalize()
    last = months.loc[complete, "Month"].max()
    age = (last.year - months["Month"].dt.year) * 12 + last.month - months["Month"].dt.month
    months["Period"] = np.select(
        [age < 0, age < 12, age < 24], ["Incomplete", "This year", "Last year"], "Earlier")
    months["MonthName"] = months["Month"].dt.strftime("%b")
    months["MonthOrder"] = (months["Month"].dt.month - last.month - 1) % 12 + 1

    spend = sales.merge(months, left_on="InvoiceMonth", right_on="Month").pivot_table(
        index="CustomerID", columns="Period", values="Revenue", aggfunc="sum", fill_value=0.0)
    before, after = spend["Last year"], spend["This year"]
    movement = pd.Series(np.select(
        [(before == 0) & (after == 0), before == 0, after == 0, after >= before],
        ["Not in either year", "New this year", "Stopped buying", "Stayed, spent more"],
        "Stayed, spent less"), index=spend.index, name="Movement")

    customers = (
        features[["CustomerID", "Country"]]
        .merge(predictions[["CustomerID", "ClusterLabel", "ChurnProbability", "PredictedCLV"]],
               on="CustomerID", validate="one_to_one")
        .merge(movement, left_on="CustomerID", right_index=True)
        .rename(columns={"ClusterLabel": "Segment"})
    )
    customers["Risk"] = np.where(customers["ChurnProbability"] > HIGH_RISK, "High", "Lower")
    facts = sales.rename(columns={"InvoiceMonth": "Month"})[
        ["CustomerID", "Month", "Revenue", "Orders"]]
    return {"months": months, "customers": customers.round(4), "sales": facts.round({"Revenue": 2})}


def main() -> None:
    kpis = pd.read_parquet(STORE / "kpis.parquet")
    tables = build_tables(
        pd.read_parquet(STORE / "customer_monthly.parquet"),
        pd.read_parquet(STORE / "features.parquet"),
        pd.read_csv(MODELS / "customer_predictions.csv"),
        pd.Timestamp(kpis["date_max"].iloc[0]),
    )
    for name, table in tables.items():
        table.to_csv(ROOT / "powerbi" / "data" / f"{name}.csv", index=False,
                     date_format="%Y-%m-%d", lineterminator="\n")
        print(f"{name}: {len(table):,} rows")


if __name__ == "__main__":
    main()
