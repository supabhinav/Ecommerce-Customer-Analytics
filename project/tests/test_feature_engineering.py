"""Tests for customer-level feature construction and segment labelling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    build_customer_aggregates,
    compute_rfm,
    name_segments,
    scale_rfm,
)


def test_rfm_computed_from_hand_checked_values(processed_transactions):
    """Customer 2 has 3 invoices totalling 50*2 + 25*2 + 40*2 = 230."""
    rfm = compute_rfm(processed_transactions).set_index("CustomerID")

    assert rfm.loc[2, "Frequency"] == 3
    assert rfm.loc[2, "Monetary"] == pytest.approx(230.0)


def test_frequency_counts_invoices_not_line_items():
    """Two line items on one invoice are a single purchase occasion."""
    transactions = pd.DataFrame(
        [
            {"CustomerID": 1, "Invoice": "X1", "InvoiceDate": pd.Timestamp("2010-05-01"),
             "TotalAmount": 10.0, "Country": "United Kingdom"},
            {"CustomerID": 1, "Invoice": "X1", "InvoiceDate": pd.Timestamp("2010-05-01"),
             "TotalAmount": 15.0, "Country": "United Kingdom"},
        ]
    )
    rfm = compute_rfm(transactions).set_index("CustomerID")

    assert rfm.loc[1, "Frequency"] == 1
    assert rfm.loc[1, "Monetary"] == pytest.approx(25.0)


def test_recency_is_one_day_for_most_recent_customer(processed_transactions):
    """Snapshot is max date + 1, so the latest purchaser has Recency 1."""
    rfm = compute_rfm(processed_transactions)
    assert rfm["Recency"].min() == 1.0


def test_average_basket_size_is_mean_invoice_total(processed_transactions):
    """Customer 2: invoices of 100, 50 and 80 -> mean 76.67."""
    aggregates = build_customer_aggregates(processed_transactions).set_index("CustomerID")
    assert aggregates.loc[2, "AverageBasketSize"] == pytest.approx((100 + 50 + 80) / 3)


def test_purchase_frequency_never_divides_by_zero():
    """A single-day customer has zero tenure; the rate must stay finite."""
    transactions = pd.DataFrame(
        [
            {"CustomerID": 9, "Invoice": "Y1", "InvoiceDate": pd.Timestamp("2010-05-01"),
             "TotalAmount": 10.0, "Country": "France"},
        ]
    )
    aggregates = build_customer_aggregates(transactions).set_index("CustomerID")

    value = aggregates.loc[9, "PurchaseFrequency"]
    assert pd.notna(value)
    assert value == pytest.approx(1.0)


@pytest.fixture
def clustered() -> pd.DataFrame:
    return pd.DataFrame({
        "Cluster": [3, 1, 4, 0, 2],
        "Recency": [10, 80, 25, 280, 340],
        "Frequency": [17, 8, 2, 3, 1],
        "Monetary": [6400, 2500, 550, 870, 230],
    })


def test_segments_are_named_by_behaviour_not_cluster_number(clustered):
    assert name_segments(clustered) == {
        3: "Champions", 1: "Loyal Customers", 4: "New Customers", 0: "At Risk",
        2: "Lost Customers",
    }
    renumbered = clustered.assign(Cluster=[0, 1, 2, 3, 4])
    assert name_segments(renumbered)[0] == "Champions"


def test_segments_need_one_cluster_for_each_name(clustered):
    with pytest.raises(ValueError, match="Expected 5 clusters, got 4"):
        name_segments(clustered.iloc[:4])


def test_a_few_huge_customers_do_not_take_over_a_segment():
    """On a raw scale, 5 giants got a cluster and the other 295 shared the rest."""
    rng = np.random.default_rng(0)
    groups = [(5, 12, 5000), (60, 6, 2000), (20, 2, 500), (250, 4, 900), (350, 1, 200)]
    rfm = pd.concat([
        pd.DataFrame({
            "Recency": recency * rng.uniform(0.8, 1.2, 60),
            "Frequency": orders * rng.uniform(0.8, 1.2, 60),
            "Monetary": spend * rng.uniform(0.8, 1.2, 60),
        })
        for recency, orders, spend in groups
    ], ignore_index=True)
    rfm.loc[:4, ["Frequency", "Monetary"]] = [300, 400_000]

    scaled, scaler = scale_rfm(rfm)
    assert abs(scaled).max() < 6  # raw scaling puts them more than 7 deviations out
    # Live scoring transforms one customer at a time and must agree.
    assert scaler.transform(rfm.iloc[[7]])[0] == pytest.approx(scaled[7])
