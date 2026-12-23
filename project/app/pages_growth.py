"""Product Picks and Campaign Planner: what to offer, and who to contact."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from app.pages_analytics import _missing, _show
from app.pages_extra import ACCENT
from src.campaign import Assumptions, plan_campaign, smallest_detectable_lift
from src.recommendation_engine import HIGH_CHURN_RISK

# --------------------------------------------------------------- Product picks


def product_picks_page(aggregates: Any, load_customer_ids: Callable[[], list[int]]) -> None:
    """Products to suggest to a customer, and products bought by the same people."""
    st.title("Product Picks")
    st.caption("Products a customer has not bought yet, based on what similar shoppers buy.")
    try:
        picks = aggregates.recommendations()
        similar = aggregates.similar_products()
        results = aggregates.recommender_results()
    except FileNotFoundError as exc:
        _missing(exc)
        return

    by_customer, by_product = st.tabs(["For a customer", "Bought by the same people"])
    with by_customer:
        customer = st.selectbox("Customer", load_customer_ids(), key="picks_customer")
        chosen = picks[picks["CustomerID"] == customer].sort_values("Rank")
        if chosen.empty:
            st.info("There are no picks for this customer yet.")
        else:
            because = chosen["ReasonProduct"].where(chosen["ReasonProduct"] != "", "Popular now")
            st.dataframe(
                chosen.assign(Because=because)[["Rank", "Product", "Because", "StockCode"]],
                column_config={"Because": "Because they bought", "StockCode": "Code"},
                use_container_width=True, hide_index=True,
            )
    with by_product:
        names = similar.drop_duplicates("StockCode").sort_values("Product")
        labels = dict(zip(names["StockCode"], names["Product"]))
        product = st.selectbox(
            "Product", list(labels), format_func=lambda code: f"{labels[code]} ({code})",
            key="picks_product")
        st.dataframe(
            similar[similar["StockCode"] == product].sort_values("Rank")[
                ["SimilarProduct", "SharedCustomers", "SimilarCode"]],
            column_config={"SimilarProduct": "Also bought", "SimilarCode": "Code",
                           "SharedCustomers": "Customers who bought both"},
            use_container_width=True, hide_index=True,
        )

    st.subheader("Does it work?")
    final = results[results["Cutoff"] == results["Cutoff"].max()].set_index("Method")["HitRate"]
    left, right = st.columns(2)
    left.metric("Product Picks", f"{final['Similar products']:.1%}")
    right.metric("Showing best sellers instead", f"{final['Best sellers']:.1%}")
    st.caption(
        "Share of customers who went on to buy at least one of their 10 picks within 90 days, "
        "in the final test period. It counts only customers who bought something new. "
        "They were not shown the picks, so this measures prediction, not extra sales."
    )


# ------------------------------------------------------------ Campaign planner

def campaign_page(predictions: pd.DataFrame) -> None:
    """Pick who to contact, what it should earn, and whether a test could prove it."""
    st.title("Campaign Planner")
    st.caption("Choose who to win back within a budget, counting the discount as a cost.")
    if predictions.empty:
        st.warning("Predictions are missing. Run: `python scripts/run_pipeline.py --download`")
        return

    first, second, third = st.columns(3)
    budget = first.number_input("Budget (£)", 100, 100_000, 5_000, step=500, key="plan_budget")
    contact = first.number_input(
        "Cost per contact (£)", 0.05, 50.0, 1.0, step=0.25, key="plan_contact")
    margin = second.slider("Profit margin (%)", 10, 80, 40, key="plan_margin")
    discount = second.slider("Discount offered (%)", 0, 50, 10, key="plan_discount")
    rate = third.slider(
        "Leavers won back (%)", 1, 40, 10, key="plan_rate",
        help="Of customers who would have left, the share the offer brings back.")
    quiet = third.slider("Skip if quiet for more than (days)", 90, 730, 365, key="plan_quiet")
    if discount >= margin:
        st.error("The discount is at least as large as the margin, so every order would lose money.")
        return
    st.info(
        "The share won back is your assumption. This data has no past campaigns to learn it from, "
        "so the plan keeps a random 20% uncontacted to measure it."
    )

    assumptions = Assumptions(
        budget=float(budget), contact_cost=float(contact), discount=discount / 100,
        margin=margin / 100, win_back_rate=rate / 100, max_quiet_days=quiet)
    plan = plan_campaign(predictions, assumptions)
    if plan.customers.empty:
        st.warning("No customer is worth contacting with these settings.")
        return

    groups = plan.customers["Group"].value_counts()
    contacted, held = int(groups.get("Contact", 0)), int(groups.get("Hold out", 0))
    figures = st.columns(4)
    figures[0].metric("Customers to contact", f"{contacted:,}")
    figures[1].metric("Expected cost", f"£{plan.cost:,.0f}")
    figures[2].metric("Expected profit", f"£{plan.profit:,.0f}")
    figures[3].metric(
        "Break-even win-back rate",
        "-" if plan.break_even_rate is None else f"{plan.break_even_rate:.1%}",
        help="Below this share, contacting these customers loses money.")

    st.subheader("Compared with simpler choices")
    fig = px.bar(
        plan.strategies, x="Profit", y="Strategy", orientation="h",
        color_discrete_sequence=[ACCENT], hover_data={"Customers": ":,", "Cost": ":,.0f",
                                                      "Profit": ":,.0f"},
        labels={"Strategy": "", "Profit": "Expected profit (£)"})
    fig.update_yaxes(categoryorder="array", categoryarray=plan.strategies["Strategy"][::-1])
    fig.update_layout(height=260)
    _show(fig)
    st.caption("Same budget and assumptions for each, before setting anyone aside for the test. "
               "Big spenders are often loyal, so discounts to them mostly give money away.")

    st.subheader("Could the test prove it?")
    risk = plan.customers["ChurnProbability"].mean()
    expected = risk * assumptions.win_back_rate
    detectable = smallest_detectable_lift(1 - risk, contacted, held)
    if detectable is None:
        st.warning("There are too few customers for a test.")
    elif detectable > expected:
        st.warning(
            f"Probably not. You expect {expected:.1%} more customers to order, but a test this "
            f"size only reliably notices {detectable:.1%} or more. Contact more customers, or "
            "repeat the campaign and combine the results.")
    else:
        st.success(
            f"Yes. You expect {expected:.1%} more customers to order, and a test this size "
            f"reliably notices {detectable:.1%} or more.")

    st.subheader("Who to contact")
    high = int((plan.customers["ChurnProbability"] > HIGH_CHURN_RISK).sum())
    st.caption(f"{high:,} of these {len(plan.customers):,} customers are at high risk of leaving. "
               "Do not contact the hold-out group, or the test is lost.")
    listing = plan.customers[[
        "CustomerID", "Group", "ClusterLabel", "ChurnProbability", "AverageBasketSize",
        "ExpectedCost", "ExpectedProfit"]]
    st.dataframe(
        listing.assign(ChurnProbability=listing["ChurnProbability"] * 100),
        column_config={
            "CustomerID": st.column_config.NumberColumn("Customer", format="%d"),
            "ClusterLabel": "Segment",
            "ChurnProbability": st.column_config.NumberColumn("Churn risk", format="%.0f%%"),
            "AverageBasketSize": st.column_config.NumberColumn("Usual order", format="£%.0f"),
            "ExpectedCost": st.column_config.NumberColumn("Expected cost", format="£%.2f"),
            "ExpectedProfit": st.column_config.NumberColumn("Expected profit", format="£%.2f"),
        },
        use_container_width=True, hide_index=True)
    st.download_button(
        "Download the list", listing.to_csv(index=False), "campaign.csv", "text/csv",
        key="plan_download")
