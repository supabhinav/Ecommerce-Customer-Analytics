"""Feature engineering utilities for customer analytics models.

This module centralizes transformations used by clustering, CLV regression,
and churn classification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.baselines import SUMMARY_COLUMNS, purchase_summary
from src.data_preprocessing import as_of

# Only clustering needs scikit-learn, so it is imported there. Feature building
# and evaluation then work without it.
if TYPE_CHECKING:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler


RFM_COLUMNS = ["Recency", "Frequency", "Monetary"]
# Recent activity: what a customer did lately and how it compares with their habit.
ACTIVITY_WINDOWS = (30, 60, 90, 180, 365)
DECAY_DAYS = {"DecayedOrders": 90.0, "DecayedOrdersLong": 240.0}
BEHAVIOUR_COLUMNS = [
    *(f"Orders{days}" for days in ACTIVITY_WINDOWS),
    *(f"Spend{days}" for days in ACTIVITY_WINDOWS),
    "SeasonOrders", "SeasonSpend",
    "GapMedian", "GapStd", "GapMax", "LastGap",
    "ActiveMonths", *DECAY_DAYS, "LastOrderValue",
    "SilenceRatio", "SilenceMax",
]

DEFAULT_SEGMENTS = ["Champions", "Loyal Customers", "At Risk", "Lost Customers"]


@dataclass
class ClusteringArtifacts:
    scaler: StandardScaler
    model: KMeans
    label_map: Dict[int, str]
    inertia_by_k: Dict[int, float]


def _inter_purchase_gaps(invoice_totals: pd.DataFrame) -> pd.DataFrame:
    """Mean days between a customer's consecutive purchase occasions.

    Customers with a single invoice have no observed gap and come back as NaN;
    the caller substitutes tenure.
    """
    ordered = invoice_totals.sort_values(["CustomerID", "InvoiceDate"])
    ordered = ordered.assign(
        GapDays=ordered.groupby("CustomerID")["InvoiceDate"].diff().dt.days
    )
    return ordered.groupby("CustomerID", as_index=False).agg(
        AvgInterPurchaseDays=("GapDays", "mean")
    )


def _recent_revenue_share(
    work: pd.DataFrame, snapshot_date: pd.Timestamp, window_days: int = 90
) -> pd.DataFrame:
    """Share of each customer's revenue earned in the trailing window.

    Separates a customer who spent 5000 last month from one who spent the same
    amount two years ago. Monetary alone cannot tell them apart, and momentum is
    what distinguishes an active account from a decaying one.
    """
    window_start = snapshot_date - pd.Timedelta(days=window_days)
    recent = work[work["InvoiceDate"] >= window_start]

    totals = work.groupby("CustomerID", as_index=False).agg(
        TotalRevenue=("TotalAmount", "sum")
    )
    recent_totals = recent.groupby("CustomerID", as_index=False).agg(
        RecentRevenue=("TotalAmount", "sum")
    )

    merged = totals.merge(recent_totals, on="CustomerID", how="left")
    merged["RecentRevenue"] = merged["RecentRevenue"].fillna(0.0)
    merged["RecentRevenueShare"] = np.where(
        merged["TotalRevenue"] > 0,
        merged["RecentRevenue"] / merged["TotalRevenue"],
        0.0,
    )

    return merged[["CustomerID", "RecentRevenueShare"]]


def _recent_behaviour(invoice_totals: pd.DataFrame, moment: pd.Timestamp) -> pd.DataFrame:
    """Orders and spend in recent windows, order rhythm, and silence against it.

    `SeasonOrders` counts orders in the same 90 days a year earlier, so a customer
    who only buys before Christmas is not mistaken for one who has left. Gaps are
    empty for customers with a single order; the caller fills them.
    """
    orders = invoice_totals.sort_values(["CustomerID", "InvoiceDate"]).copy()
    orders["Age"] = (moment - orders["InvoiceDate"]).dt.total_seconds() / 86400.0
    by_customer = orders.groupby("CustomerID")
    orders["Gap"] = by_customer["InvoiceDate"].diff().dt.total_seconds() / 86400.0
    orders["Month"] = orders["InvoiceDate"].dt.year * 12 + orders["InvoiceDate"].dt.month

    result = pd.DataFrame(index=pd.Index(orders["CustomerID"].unique(), name="CustomerID"))

    def add_window(names: Tuple[str, str], inside: pd.Series) -> None:
        totals = orders[inside].groupby("CustomerID")["InvoiceTotal"]
        result[names[0]] = totals.size()
        result[names[1]] = totals.sum()
        result[list(names)] = result[list(names)].fillna(0.0).astype(float)

    for days in ACTIVITY_WINDOWS:
        add_window((f"Orders{days}", f"Spend{days}"), orders["Age"] <= days)
    add_window(("SeasonOrders", "SeasonSpend"), orders["Age"].between(275, 365, inclusive="right"))

    by_customer = orders.groupby("CustomerID")
    result["GapMedian"] = by_customer["Gap"].median()
    result["GapStd"] = by_customer["Gap"].std().fillna(0.0)
    result["GapMax"] = by_customer["Gap"].max()
    result["LastGap"] = by_customer["Gap"].last()
    result["ActiveMonths"] = by_customer["Month"].nunique().astype(float)
    for name, days in DECAY_DAYS.items():
        weight = np.exp(-orders["Age"] / days)
        result[name] = weight.groupby(orders["CustomerID"]).sum()
    result["LastOrderValue"] = by_customer["InvoiceTotal"].last()
    return result.reset_index()


def build_customer_aggregates(
    transactions: pd.DataFrame, snapshot_date: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Build base customer-level aggregates used across tasks.

    `snapshot_date` is the day recency and tenure are measured from. It defaults
    to the day after the last purchase in `transactions`.
    """
    work = transactions.copy()
    work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"], errors="coerce")

    # StockCode/Quantity only enrich the behavioural features, so narrower
    # frames (RFM-only callers, tests) still work with neutral defaults.
    if "StockCode" not in work.columns:
        work["StockCode"] = "UNKNOWN"
    if "Quantity" not in work.columns:
        work["Quantity"] = 1

    invoice_totals = (
        work.groupby(["CustomerID", "Invoice"], as_index=False)
        .agg(
            InvoiceTotal=("TotalAmount", "sum"),
            InvoiceDate=("InvoiceDate", "max"),
            InvoiceItems=("Quantity", "sum"),
        )
    )

    if snapshot_date is None:
        snapshot_date = work["InvoiceDate"].max() + pd.Timedelta(days=1)

    base = work.groupby("CustomerID", as_index=False).agg(
        LastPurchaseDate=("InvoiceDate", "max"),
        FirstPurchaseDate=("InvoiceDate", "min"),
        Monetary=("TotalAmount", "sum"),
        Frequency=("Invoice", "nunique"),
        DistinctProducts=("StockCode", "nunique"),
        Country=("Country", lambda x: x.mode().iloc[0] if not x.mode().empty else "Unknown"),
    )

    basket = invoice_totals.groupby("CustomerID", as_index=False).agg(
        AverageBasketSize=("InvoiceTotal", "mean"),
        AvgItemsPerInvoice=("InvoiceItems", "mean"),
    )

    base = base.merge(basket, on="CustomerID", how="left")
    base["Recency"] = (snapshot_date - base["LastPurchaseDate"]).dt.days.astype(float)
    base["Tenure"] = (snapshot_date - base["FirstPurchaseDate"]).dt.days.astype(float)

    customer_age_days = (base["LastPurchaseDate"] - base["FirstPurchaseDate"]).dt.days.clip(lower=1)
    base["PurchaseFrequency"] = base["Frequency"] / customer_age_days

    base = base.merge(_inter_purchase_gaps(invoice_totals), on="CustomerID", how="left")
    base["AvgInterPurchaseDays"] = base["AvgInterPurchaseDays"].fillna(base["Tenure"])

    base = base.merge(_recent_revenue_share(work, snapshot_date), on="CustomerID", how="left")
    base["RecentRevenueShare"] = base["RecentRevenueShare"].fillna(0.0)

    moment = snapshot_date - pd.Timedelta(days=1)
    base = base.merge(_recent_behaviour(invoice_totals, moment), on="CustomerID", how="left")
    for column in ("GapMedian", "GapMax", "LastGap"):
        base[column] = base[column].fillna(base["AvgInterPurchaseDays"])
    base["SilenceRatio"] = base["Recency"] / base["GapMedian"].clip(lower=1.0)
    base["SilenceMax"] = base["Recency"] / base["GapMax"].clip(lower=1.0)

    # Inputs of the BG/NBD model, kept with the rest so it can be served too.
    base = base.merge(
        purchase_summary(work, moment), on="CustomerID", how="left"
    )

    return base[[
        "CustomerID",
        "Country",
        "Recency",
        "Frequency",
        "Monetary",
        "AverageBasketSize",
        "PurchaseFrequency",
        "Tenure",
        "AvgInterPurchaseDays",
        "DistinctProducts",
        "AvgItemsPerInvoice",
        "RecentRevenueShare",
        *BEHAVIOUR_COLUMNS,
        *SUMMARY_COLUMNS,
        "FirstPurchaseDate",
        "LastPurchaseDate",
    ]]


def compute_rfm(transactions: pd.DataFrame, snapshot_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Compute RFM features at customer level."""
    work = transactions.copy()
    work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"], errors="coerce")

    if snapshot_date is None:
        snapshot_date = work["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = work.groupby("CustomerID", as_index=False).agg(
        LastPurchaseDate=("InvoiceDate", "max"),
        Frequency=("Invoice", "nunique"),
        Monetary=("TotalAmount", "sum"),
    )
    rfm["Recency"] = (snapshot_date - rfm["LastPurchaseDate"]).dt.days.astype(float)

    return rfm[["CustomerID", "Recency", "Frequency", "Monetary"]]


def scale_rfm(rfm_df: pd.DataFrame) -> Tuple[np.ndarray, StandardScaler]:
    """Scale RFM columns for clustering."""
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    scaled = scaler.fit_transform(rfm_df[RFM_COLUMNS])
    return scaled, scaler


def elbow_inertia(scaled_rfm: np.ndarray, min_k: int = 2, max_k: int = 10) -> Dict[int, float]:
    """Compute inertia values for elbow method."""
    from sklearn.cluster import KMeans

    inertias: Dict[int, float] = {}
    for k in range(min_k, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        model.fit(scaled_rfm)
        inertias[k] = float(model.inertia_)
    return inertias


def choose_k_from_elbow(inertia_by_k: Dict[int, float]) -> int:
    """Select K using the largest absolute second derivative heuristic."""
    ks = sorted(inertia_by_k.keys())
    if len(ks) < 3:
        return ks[0]

    values = np.array([inertia_by_k[k] for k in ks], dtype=float)
    second_diff = np.diff(values, n=2)
    if len(second_diff) == 0:
        return ks[0]

    # second_diff index i maps to ks[i+1]
    elbow_index = int(np.argmax(np.abs(second_diff))) + 1
    return ks[elbow_index]


def _cluster_business_score(summary: pd.DataFrame) -> pd.Series:
    """Higher score means higher-value customer segment."""
    recency_score = (-summary["Recency"]).rank(method="average")
    frequency_score = summary["Frequency"].rank(method="average")
    monetary_score = summary["Monetary"].rank(method="average")
    return recency_score + frequency_score + monetary_score


def map_cluster_labels(rfm_with_cluster: pd.DataFrame) -> Dict[int, str]:
    """Map numeric cluster IDs to business-friendly labels."""
    summary = rfm_with_cluster.groupby("Cluster", as_index=False).agg(
        Recency=("Recency", "mean"),
        Frequency=("Frequency", "mean"),
        Monetary=("Monetary", "mean"),
    )
    summary["Score"] = _cluster_business_score(summary)
    summary = summary.sort_values("Score", ascending=False).reset_index(drop=True)

    ordered_clusters = summary["Cluster"].tolist()
    label_map: Dict[int, str] = {}

    if len(ordered_clusters) >= 4:
        label_map[ordered_clusters[0]] = "Champions"
        label_map[ordered_clusters[1]] = "Loyal Customers"
        label_map[ordered_clusters[-2]] = "At Risk"
        label_map[ordered_clusters[-1]] = "Lost Customers"

        for cluster_id in ordered_clusters:
            if cluster_id not in label_map:
                label_map[cluster_id] = "Regular Customers"
    else:
        # Fallback if K < 4.
        fallback_labels = DEFAULT_SEGMENTS[: len(ordered_clusters)]
        for cluster_id, segment in zip(ordered_clusters, fallback_labels):
            label_map[cluster_id] = segment

    return label_map


def run_rfm_clustering(
    transactions: pd.DataFrame,
    min_k: int = 2,
    max_k: int = 10,
) -> Tuple[pd.DataFrame, ClusteringArtifacts]:
    """Train KMeans on RFM and return customer segments with artifacts."""
    from sklearn.cluster import KMeans

    rfm = compute_rfm(transactions)
    scaled_rfm, scaler = scale_rfm(rfm)
    inertia_by_k = elbow_inertia(scaled_rfm, min_k=min_k, max_k=max_k)

    k_opt = choose_k_from_elbow(inertia_by_k)
    model = KMeans(n_clusters=k_opt, random_state=42, n_init=20)
    clusters = model.fit_predict(scaled_rfm)

    result = rfm.copy()
    result["Cluster"] = clusters

    label_map = map_cluster_labels(result)
    result["ClusterLabel"] = result["Cluster"].map(label_map)

    artifacts = ClusteringArtifacts(
        scaler=scaler,
        model=model,
        label_map=label_map,
        inertia_by_k=inertia_by_k,
    )
    return result, artifacts


def build_clv_dataset(
    transactions: pd.DataFrame,
    horizon_days: int = 90,
    cutoff_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Create CLV regression dataset with next `horizon_days` revenue target.

    The cutoff defaults to `horizon_days` before the last purchase. Given a
    ledger, features show cancellations known at the cutoff, and the target
    excludes purchases cancelled by the end of the window.
    """
    work = transactions.copy()
    work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"], errors="coerce")

    if cutoff_date is None:
        cutoff_date = work["InvoiceDate"].max() - pd.Timedelta(days=horizon_days)
    window_end = cutoff_date + pd.Timedelta(days=horizon_days)

    history = as_of(work, cutoff_date)
    future = as_of(work, window_end)
    future = future[future["InvoiceDate"] > cutoff_date]

    history_features = build_customer_aggregates(
        history, snapshot_date=cutoff_date + pd.Timedelta(days=1)
    )
    future_target = future.groupby("CustomerID", as_index=False).agg(FutureRevenue=("TotalAmount", "sum"))

    dataset = history_features.merge(future_target, on="CustomerID", how="left")
    dataset["FutureRevenue"] = dataset["FutureRevenue"].fillna(0.0)

    return dataset


def build_churn_dataset(
    transactions: pd.DataFrame,
    clv_predictions: pd.DataFrame,
    cluster_labels: pd.DataFrame | None = None,
    threshold_days: int = 90,
    dynamic_threshold: bool = False,
) -> Tuple[pd.DataFrame, int]:
    """Create churn classification dataset using a temporal future-window label.

    ChurnLabel = 1 when a customer has no purchases in the next `threshold_days`
    after the cutoff date. Features are built only from history up to cutoff.
    """
    work = transactions.copy()
    work["InvoiceDate"] = pd.to_datetime(work["InvoiceDate"], errors="coerce")

    max_date = work["InvoiceDate"].max()
    cutoff_date = max_date - pd.Timedelta(days=threshold_days)

    history = work[work["InvoiceDate"] <= cutoff_date].copy()
    future = work[(work["InvoiceDate"] > cutoff_date) & (work["InvoiceDate"] <= max_date)].copy()

    base = build_customer_aggregates(history)

    if cluster_labels is None:
        history_segments, _ = run_rfm_clustering(history)
        cluster_labels = history_segments[["CustomerID", "ClusterLabel"]].copy()

    active_in_future = future.groupby("CustomerID", as_index=False).size()[["CustomerID"]]
    active_in_future["HasFuturePurchase"] = 1

    data = base.merge(clv_predictions[["CustomerID", "PredictedCLV"]], on="CustomerID", how="left")
    data = data.merge(cluster_labels[["CustomerID", "ClusterLabel"]], on="CustomerID", how="left")
    data = data.merge(active_in_future, on="CustomerID", how="left")

    data["PredictedCLV"] = data["PredictedCLV"].fillna(data["PredictedCLV"].median())
    data["ClusterLabel"] = data["ClusterLabel"].fillna("Regular Customers")
    data["HasFuturePurchase"] = data["HasFuturePurchase"].fillna(0).astype(int)
    data["ChurnLabel"] = 1 - data["HasFuturePurchase"]
    data = data.drop(columns=["HasFuturePurchase"])

    # Preserve return contract: second element is the churn horizon in days.
    return data, threshold_days


def make_recommendation_actions(cluster_label: str, predicted_clv: float, churn_probability: float, clv_high_threshold: float) -> List[str]:
    """Business-rule recommendations from model outputs."""
    actions: List[str] = []

    if churn_probability > 0.7:
        actions.append("Offer Discount")

    if predicted_clv >= clv_high_threshold:
        actions.append("Mark as VIP")

    if cluster_label == "At Risk":
        actions.append("Send Retention Campaign")

    if not actions:
        actions.append("Maintain Engagement")

    return actions
