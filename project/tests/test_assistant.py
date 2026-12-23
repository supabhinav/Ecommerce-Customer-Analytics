"""The assistant must answer with the right figure or refuse, never guess."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.analytics_store import AnalyticsAggregates
from src.assistant import EXAMPLES, Assistant

PROJECT = Path(__file__).resolve().parents[1]


class Tables:
    """Two countries and four months, small enough to check by hand."""

    def kpis(self):
        return {"unique_customers": 5, "date_max": "2011-02-09"}

    def country_revenue(self):
        return pd.DataFrame({"Country": ["United Kingdom", "France", "Unspecified"],
                             "Revenue": [900.0, 300.0, 5000.0], "Customers": [4, 1, 9],
                             "Orders": [9, 2, 1]})

    def monthly_revenue(self):
        return pd.DataFrame({
            "InvoiceMonth": pd.to_datetime(["2010-11-01", "2010-12-01", "2011-01-01", "2011-02-01"]),
            "Revenue": [400.0, 600.0, 150.0, 50.0], "Orders": [4, 3, 3, 1],
            "Customers": [3, 2, 3, 1]})

    def top_products(self):
        return pd.DataFrame({"Description": ["Lamp", "Cup"], "Revenue": [700.0, 500.0],
                             "Units": [7, 50]})

    def returns_monthly(self):
        return pd.DataFrame({
            "InvoiceMonth": pd.to_datetime(["2010-12-01", "2011-01-01"]),
            "Returned": [30.0, 20.0], "Sold": [600.0, 400.0], "ReturnRate": [0.05, 0.05]})

    def returns_products(self):
        return pd.DataFrame({"Description": ["Lamp", "Cup", "Pin"],
                             "Returned": [300.0, 200.0, 9.0], "Sold": [9000.0, 1000.0, 10.0],
                             "ReturnRate": [0.033, 0.2, 0.9]})


@pytest.fixture
def assistant() -> Assistant:
    return Assistant(Tables(), pd.DataFrame({
        "CustomerID": [1, 2, 3, 4, 5],
        "ClusterLabel": ["Champions", "Loyal Customers", "At Risk", "At Risk", "Lost Customers"],
        "Monetary": [800.0, 200.0, 100.0, 60.0, 40.0], "Frequency": [5, 2, 2, 1, 1],
        "ChurnProbability": [0.1, 0.3, 0.8, 0.6, 0.9],
        "PredictedCLV": [500.0, 100.0, 20.0, 20.0, 0.0],
        "RecommendedActions": ["Normal Engagement"] * 2 + ["Offer Discount"] * 3}))


@pytest.mark.parametrize("question,expected", [
    ("What was our revenue?", "£1,200"),
    ("revenue in 2010", "£1,000"),
    ("Sales in Jan 2011", "£150"),
    ("How many orders did we get in December 2010?", "**3**"),
    ("average order value in the UK", "£100.00"),
    ("Which country spends the least?", "**France** has the lowest revenue: **£300**"),
    ("Which country has the most customers?", "**United Kingdom**"),
    ("best month", "**December 2010**"),
    ("top 1 products", "**Lamp** has the highest revenue: **£700**."),
    ("Who are our best customers?", "**Customer 1**"),
    ("best segment", "**Champions** has the highest revenue: **£800**"),
    ("how many customers are in France", "**1** customers"),
    ("how many at risk customers do we have", "**2** customers are in the At Risk segment"),
    ("how many customers are at high risk of leaving?", "**2** of 5"),
    ("How many at risk customers are likely to leave?", "**1** of 2 At Risk"),
    ("Which segment has the highest churn risk?", "**Lost Customers**"),
    ("What is our return rate?", "**5.0%**"),
    ("Which products are returned most?", "**Lamp**"),
    ("predicted spend for champions", "**£500**"),
    ("What should we do for at risk customers?", "**Offer Discount**"),
    ("what should we do for customer 3?", "**Customer 3** is in the At Risk segment"),
])
def test_answers_match_the_tables(assistant, question, expected):
    answer = assistant.ask(question)
    assert answer.answered, answer.text
    assert expected in answer.text
    assert answer.source and answer.definition and answer.understood


@pytest.mark.parametrize("question,reason", [
    # One unknown word changes the meaning, so it is named rather than ignored.
    ("What was our profit in 2010?", '"profit"'),
    ("revenue not in France", '"not"'),
    ("revenue in Narnia", '"narnia"'),
    ("revenue last month", '"last"'),
    ("what will revenue be", '"will"'),
    ("revenue from 2010 to 2011", '"to"'),
    ("how many customers spent more than 1000", '"more"'),
    ("how many customers come back within 3 months", '"within"'),
    # Understood, but the tables cannot give it, so no filter is quietly dropped.
    ("revenue in France in 2010", "combination"),
    ("revenue from new customers", "combination"),
    ("how many customers in France are likely to leave", "combination"),
    ("revenue by product in 2010", "for a period"),
    ("revenue per customer", "averages per customer"),
    ("revenue churn", "one at a time"),
    ("how many products do we sell", "not products"),
    ("how many customers did we have in 2010", "same people twice"),
    ("lowest products", "not the lowest"),
    ("revenue in 2015", "nothing for 2015"),
    ("customer 99", "no customer 99"),
    ("top 500 customers", "between 1 and 50"),
    ("hello", '"hello"'),
    ("", "Type a question"),
])
def test_refuses_instead_of_guessing(assistant, question, reason):
    answer = assistant.ask(question)
    assert not answer.answered, answer.text
    assert reason in answer.text


def test_incomplete_month_cannot_be_the_worst_month(assistant):
    """February has nine days of sales, so its low total means nothing."""
    answer = assistant.ask("worst month for sales")
    assert "**January 2011** has the lowest" in answer.text
    assert "February 2011 is left out" in answer.notes[0]


def test_worst_means_highest_for_returns(assistant):
    answer = assistant.ask("which product has the worst return rate")
    # Pin has a higher rate, but on only £10 of sales.
    assert "**Cup** has the highest return rate: **20.0%**" in answer.text


@pytest.fixture(scope="module")
def page() -> AppTest:
    script = f"""
import sys
if {str(PROJECT)!r} not in sys.path:
    sys.path.insert(0, {str(PROJECT)!r})
from pathlib import Path
import pandas as pd
from app.assistant_page import assistant_page
from src.analytics_store import AnalyticsAggregates
root = Path({str(PROJECT)!r})
assistant_page(AnalyticsAggregates(root / "feature_store"),
               pd.read_csv(root / "models" / "customer_predictions.csv"))
"""
    return AppTest.from_string(script, default_timeout=60).run()


def test_every_example_on_the_page_is_answered(page):
    for number, _ in enumerate(EXAMPLES):
        page.button(key=f"example_{number}").click().run()
    assert not page.exception and not page.error and not page.warning


def test_page_shows_a_refusal(page):
    page.chat_input[0].set_value("What was our profit?").run()
    assert not page.exception
    assert "profit" in page.warning[0].value


def test_real_totals_agree_with_the_headline_figure():
    tables = AnalyticsAggregates(PROJECT / "feature_store")
    predictions = pd.read_csv(PROJECT / "models" / "customer_predictions.csv")
    answer = Assistant(tables, predictions).ask("total revenue")
    assert f"£{tables.kpis()['total_revenue']:,.0f}" in answer.text
