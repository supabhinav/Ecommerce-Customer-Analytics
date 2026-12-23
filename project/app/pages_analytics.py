"""Segment, cohort and returns pages, drawn from precomputed tables."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.pages_extra import ACCENT, SEGMENT_COLOURS, _currency
from src.customer_analytics import retention_curve

# From nearly transparent to the accent, so it reads on light and dark themes.
_INTENSITY = [[0.0, "rgba(21,101,192,0.06)"], [1.0, ACCENT]]
_MARGIN = dict(t=16, b=8, l=8, r=8)
# Goods bought in the last weeks may still come back.
_SETTLING_DAYS = 90
_FIRST_YEAR = 12


def _show(fig: go.Figure) -> None:
    fig.update_layout(margin=_MARGIN)
    st.plotly_chart(fig, use_container_width=True)


def _missing(exc: FileNotFoundError) -> None:
    st.error(f"{exc}")


# --------------------------------------------------------------------- Cohorts

def cohorts_page(aggregates: Any) -> None:
    """How many new customers come back, and what they go on to spend."""
    st.title("Cohorts & Retention")
    st.caption(
        "Customers grouped by the month of their first order, then followed over time. "
        "Cancelled orders do not count."
    )
    try:
        cohorts = aggregates.cohorts()
    except FileNotFoundError as exc:
        _missing(exc)
        return

    if cohorts.empty:
        st.info("Retention needs at least one complete month of data.")
        return

    curve = retention_curve(cohorts)
    curve = curve[curve["MonthsSince"] <= _FIRST_YEAR]
    by_month = curve.set_index("MonthsSince")
    for column, month in zip(st.columns(4), (1, 3, 6, 12)):
        known = month in by_month.index
        column.metric(
            f"Buying in month {month}",
            f"{by_month.loc[month, 'Retention']:.1%}" if known else "n/a",
        )

    left, right = st.columns(2)
    with left:
        st.subheader("Customers who buy again")
        fig = px.line(
            curve[curve["MonthsSince"] > 0], x="MonthsSince", y="Retention", markers=True,
            hover_data={"Cohorts": True, "Retention": ":.1%"},
            labels={"MonthsSince": "Months since first order", "Retention": "Bought that month"},
            color_discrete_sequence=[ACCENT],
        )
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        _show(fig)
    with right:
        st.subheader("Total spend per customer")
        fig = px.line(
            curve, x="MonthsSince", y="SpendPerCustomer", markers=True,
            hover_data={"Cohorts": True, "SpendPerCustomer": ":,.0f"},
            labels={
                "MonthsSince": "Months since first order",
                "SpendPerCustomer": "Average spend to date",
            },
            color_discrete_sequence=[ACCENT],
        )
        fig.update_yaxes(rangemode="tozero")
        _show(fig)
    st.caption(
        "Averages leave out the first cohort, whose customers were mostly not new. Later "
        "months cover fewer cohorts; hover to see how many."
    )

    st.subheader("Retention by joining month")
    first = cohorts.loc[cohorts["ExistingCustomers"], "Cohort"].min()
    labelled = cohorts.assign(Joined=cohorts["Cohort"].dt.strftime("%b %Y"))
    labelled.loc[labelled["Cohort"] == first, "Joined"] += " (existing)"
    order = labelled.drop_duplicates("Cohort")["Joined"]
    grid = labelled.pivot(index="Joined", columns="MonthsSince", values="Retention").loc[order]
    # Month 0 is always 100% and would wash out every other cell.
    grid = grid.drop(columns=0)
    fig = go.Figure(go.Heatmap(
        z=grid.to_numpy(), x=grid.columns, y=grid.index, colorscale=_INTENSITY,
        zmin=0, xgap=2, ygap=2, hoverongaps=False,
        colorbar=dict(title="Bought", tickformat=".0%"),
        hovertemplate="Joined %{y}<br>Month %{x}: %{z:.1%}<extra></extra>",
    ))
    fig.update_xaxes(title="Months since first order", showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_layout(height=560)
    _show(fig)

    with st.expander("Show as a table"):
        sizes = labelled.drop_duplicates("Cohort").set_index("Joined")["CohortSize"]
        table = grid.map(lambda share: "" if pd.isna(share) else f"{share:.0%}")
        table.columns = [str(month) for month in table.columns]
        table.insert(0, "New customers", sizes)
        st.dataframe(table, use_container_width=True)
    st.download_button(
        "Download cohort CSV", data=cohorts.to_csv(index=False).encode("utf-8"),
        file_name="cohorts.csv", mime="text/csv", key="cohorts_csv",
    )


# --------------------------------------------------------------------- Returns

def _return_columns() -> dict:
    return {
        "Returned": st.column_config.NumberColumn("Returned value", format="%.0f"),
        "ReturnedUnits": st.column_config.NumberColumn("Returned units", format="%.0f"),
        "ReturningCustomers": st.column_config.NumberColumn("Customers returning it"),
        "Sold": st.column_config.NumberColumn("Sold value", format="%.0f"),
        "RatePercent": st.column_config.NumberColumn("Return rate", format="%.1f%%"),
        "StockCode": "Code",
        "CustomerID": "Customer",
    }


def returns_page(aggregates: Any) -> None:
    """What comes back, how soon, and which products and customers drive it."""
    st.title("Returns")
    st.caption(
        "Cancelled orders are split in two. **Corrections** are cancelled within a day, "
        "most likely mistakes in the order. **Returns** come later. The return rate leaves "
        "corrections out."
    )
    try:
        monthly = aggregates.returns_monthly()
        products = aggregates.returns_products()
        customers = aggregates.returns_customers()
        timing = aggregates.returns_timing()
        newest = pd.Timestamp(aggregates.kpis()["date_max"])
    except FileNotFoundError as exc:
        _missing(exc)
        return

    sold, returned = monthly["Sold"].sum(), monthly["Returned"].sum()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Return rate", f"{returned / sold:.1%}" if sold else "n/a")
    c2.metric("Returned value", _currency(returned))
    c3.metric("Corrected value", _currency(monthly["Corrected"].sum()))
    c4.metric("Customers returning", f"{len(customers):,}")

    left, right = st.columns(2)
    with left:
        st.subheader("Return rate by month of purchase")
        settled = newest - pd.Timedelta(days=_SETTLING_DAYS)
        shown = monthly[monthly["InvoiceMonth"] + pd.offsets.MonthEnd(0) <= settled]
        fig = px.line(
            shown, x="InvoiceMonth", y="ReturnRate", markers=True,
            hover_data={"ReturnRate": ":.1%", "Returned": ":,.0f", "Sold": ":,.0f"},
            labels={"InvoiceMonth": "Month bought", "ReturnRate": "Return rate"},
            color_discrete_sequence=[ACCENT],
        )
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        _show(fig)
        st.caption(
            f"The last {_SETTLING_DAYS} days are left out, because those goods may still "
            "come back."
        )
    with right:
        st.subheader("Time from purchase to cancellation")
        fig = px.bar(
            timing, x="Timing", y="Cancelled",
            hover_data={"Cancelled": ":,.0f", "Lines": ":,"},
            labels={"Timing": "", "Cancelled": "Cancelled value", "Lines": "Order lines"},
            color_discrete_sequence=[ACCENT],
        )
        fig.update_traces(width=0.6)
        _show(fig)

    st.subheader("Products")
    minimum = st.slider(
        "Only products with sales of at least", 0, 20_000, 1_000, step=500,
        key="returns_minimum",
        help="A rate based on a handful of sales says little.",
    )
    sort_by = st.radio(
        "Sort by", ["Returned value", "Return rate"], horizontal=True, key="returns_sort"
    )
    column = "Returned" if sort_by == "Returned value" else "ReturnRate"
    chosen = products[products["Sold"] >= minimum].sort_values(column, ascending=False)
    chosen = chosen.assign(RatePercent=chosen["ReturnRate"] * 100)
    st.dataframe(
        chosen[[
            "StockCode", "Description", "Returned", "RatePercent", "Sold",
            "ReturnedUnits", "ReturningCustomers",
        ]].head(50),
        column_config=_return_columns(), use_container_width=True, hide_index=True,
    )
    st.caption(
        "Many customers returning a product points to the product. One or two customers "
        "returning a lot points to a bulk order that went wrong."
    )

    st.subheader("Customers")
    by_customer = customers.assign(RatePercent=customers["ReturnRate"] * 100)
    st.dataframe(
        by_customer[[
            "CustomerID", "Country", "Returned", "RatePercent", "Sold", "ReturnedUnits",
        ]].head(50),
        column_config=_return_columns(), use_container_width=True, hide_index=True,
    )
    st.download_button(
        "Download product returns CSV", data=products.to_csv(index=False).encode("utf-8"),
        file_name="product_returns.csv", mime="text/csv", key="returns_csv",
    )


# ---------------------------------------------------------------- Segmentation

SEGMENT_MEANING = {
    "Champions": "Buy often, spend most, ordered recently",
    "Loyal Customers": "Order regularly, a step below Champions",
    "New Customers": "Ordered recently, but only once or twice",
    "At Risk": "Used to order, now quiet for months",
    "Lost Customers": "Usually one small order, long ago",
}


def segmentation_page(segments: pd.DataFrame, predictions: pd.DataFrame) -> None:
    """Who the segments are, what each is worth, and how likely each is to leave."""
    st.title("Segmentation")
    if segments.empty or predictions.empty:
        st.warning("Segments are missing. Run: `python scripts/run_pipeline.py --download`")
        return
    st.caption("Customers grouped by how recently, how often and how much they buy.")

    summary = predictions.groupby("ClusterLabel").agg(
        Customers=("CustomerID", "size"), Spend=("Monetary", "sum"),
        Recency=("Recency", "median"), Frequency=("Frequency", "median"),
        Typical=("Monetary", "median"), Churn=("ChurnProbability", "mean"),
    )
    order = [name for name in SEGMENT_COLOURS if name in summary.index]
    summary = summary.loc[order].reset_index()
    summary["Share"] = summary["Spend"] / summary["Spend"].sum() * 100
    summary["Churn"] *= 100

    left, right = st.columns(2)
    for column, title, measure, label in (
        (left, "Customers", "Customers", "Customers"),
        (right, "Share of all revenue", "Share", "Share of revenue (%)"),
    ):
        with column:
            st.subheader(title)
            fig = px.bar(
                summary, x=measure, y="ClusterLabel", orientation="h",
                color="ClusterLabel", color_discrete_map=SEGMENT_COLOURS,
                labels={"ClusterLabel": "", measure: label},
                hover_data={measure: ":,.1f" if measure == "Share" else ":,"},
            )
            fig.update_layout(showlegend=False)
            fig.update_yaxes(categoryorder="array", categoryarray=order[::-1])
            _show(fig)

    st.subheader("What each segment looks like")
    summary["Meaning"] = summary["ClusterLabel"].map(SEGMENT_MEANING)
    st.dataframe(
        summary[[
            "ClusterLabel", "Meaning", "Customers", "Recency", "Frequency", "Typical", "Churn",
        ]],
        column_config={
            "ClusterLabel": "Segment",
            "Recency": st.column_config.NumberColumn("Days since order", format="%.0f"),
            "Frequency": st.column_config.NumberColumn("Orders", format="%.0f"),
            "Typical": st.column_config.NumberColumn("Total spend", format="%.0f"),
            "Churn": st.column_config.NumberColumn("Churn risk", format="%.0f%%"),
        },
        use_container_width=True, hide_index=True,
    )
    st.caption("Days, orders and spend are for the middle customer. Churn risk is the average.")

    st.subheader("Every customer")
    fig = px.scatter(
        segments, x="Recency", y="Monetary", color="ClusterLabel",
        color_discrete_map=SEGMENT_COLOURS, category_orders={"ClusterLabel": order},
        hover_data=["CustomerID", "Frequency"], log_x=True, log_y=True, opacity=0.55,
        labels={
            "Recency": "Days since last order", "Monetary": "Total spend",
            "ClusterLabel": "Segment", "Frequency": "Orders",
        },
    )
    fig.update_traces(marker_size=5)
    _show(fig)
    st.caption("Both axes use a log scale, so each gridline is a multiple of the last.")
