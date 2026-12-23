"""Suggest products a customer has not bought yet.

Two products are similar when the same customers buy both. A customer's picks are
the products most similar to what they bought, counting recent purchases more.
Only products sold in the last 90 days are suggested.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from src.data_preprocessing import as_of

ACTIVE_DAYS = 90
TASTE_DAYS = 120.0
# Holds back pairs that look alike only because one or two people bought them.
SHRINKAGE = 10.0
TOP_K = 10
_BATCH = 1000

RECOMMENDATION_COLUMNS = ["CustomerID", "Rank", "StockCode", "Product", "Reason", "ReasonProduct"]
SIMILAR_COLUMNS = ["StockCode", "Product", "Rank", "SimilarCode", "SimilarProduct", "SharedCustomers"]
SIMILAR, POPULAR = "Similar to a past purchase", "Popular now"


@dataclass(frozen=True)
class ProductRecommender:
    """Customer purchases and product similarity as they stood on one date."""

    customers: pd.Index
    products: pd.Index
    names: pd.Series
    bought: sparse.csr_matrix
    taste: sparse.csr_matrix
    shared: sparse.csr_matrix
    similarity: sparse.csr_matrix
    recent_buyers: np.ndarray

    @classmethod
    def fit(cls, history: pd.DataFrame, moment: pd.Timestamp) -> "ProductRecommender":
        """Learn from purchases standing at `moment`. Rows after it must be removed first."""
        customers = pd.Index(np.sort(history["CustomerID"].unique()))
        products = pd.Index(np.sort(history["StockCode"].unique()))
        rows = customers.get_indexer(history["CustomerID"])
        columns = products.get_indexer(history["StockCode"])
        shape = (len(customers), len(products))
        age = (moment - history["InvoiceDate"]).dt.total_seconds().to_numpy() / 86400.0

        def matrix(values: np.ndarray, keep: np.ndarray | slice = slice(None)) -> sparse.csr_matrix:
            return sparse.csr_matrix((values[keep], (rows[keep], columns[keep])), shape=shape)

        bought = matrix(np.ones(len(history))).sign().tocsr()
        # A product bought weekly should not drown out everything else, so cap at 1.
        taste = matrix(np.exp(-age / TASTE_DAYS)).minimum(1.0).tocsr()
        recent = matrix(np.ones(len(history)), age <= ACTIVE_DAYS).sign()

        shared = (bought.T @ bought).tolil()
        shared.setdiag(0)
        shared = shared.tocsr()
        shared.eliminate_zeros()
        buyers = np.asarray(bought.sum(axis=0)).ravel()
        scale = sparse.diags(1.0 / np.sqrt(buyers + SHRINKAGE))
        names = (
            history.sort_values("InvoiceDate").groupby("StockCode")["Description"].last()
            .reindex(products).fillna("Unknown product")
        )
        return cls(customers, products, names, bought, taste, shared,
                   (scale @ shared @ scale).tocsr(), np.asarray(recent.sum(axis=0)).ravel())

    def _scores(self, rows: np.ndarray) -> np.ndarray:
        """Score every product for some customers; unavailable ones get -1."""
        scores = np.asarray((self.taste[rows] @ self.similarity).todense())
        # Best sellers break ties and fill in for customers with no useful history.
        popularity = self.recent_buyers / max(self.recent_buyers.max(), 1.0) * 1e-9
        scores = scores + popularity
        scores[:, self.recent_buyers == 0] = -1.0
        scores[self.bought[rows].nonzero()] = -1.0
        return scores

    def top(self, customer_ids: np.ndarray, k: int = TOP_K) -> tuple[np.ndarray, np.ndarray]:
        """Best product positions and scores per customer, best first."""
        rows = self.customers.get_indexer(customer_ids)
        if (rows < 0).any():
            raise KeyError("Every customer must have a purchase in the history")
        k = min(k, len(self.products))
        picks, values = [], []
        for start in range(0, len(rows), _BATCH):
            scores = self._scores(rows[start:start + _BATCH])
            order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
            picks.append(order)
            values.append(np.take_along_axis(scores, order, axis=1))
        if not picks:
            return np.empty((0, k), dtype=int), np.empty((0, k))
        return np.vstack(picks), np.vstack(values)

    def recommendations(self, k: int = TOP_K) -> pd.DataFrame:
        """Ranked picks for every customer, each with the purchase that led to it."""
        picks, scores = self.top(self.customers.to_numpy(), k)
        by_product = self.similarity.tocsc()
        names = self.names.to_numpy()
        records = []
        for row, customer in enumerate(self.customers):
            owned = self.taste[row]
            for rank, (product, score) in enumerate(zip(picks[row], scores[row]), start=1):
                if score < 0:
                    break
                links = by_product[:, product].toarray().ravel()[owned.indices] * owned.data
                similar = links.size > 0 and links.max() > 0
                because = names[owned.indices[links.argmax()]] if similar else ""
                records.append((int(customer), rank, self.products[product], names[product],
                                SIMILAR if similar else POPULAR, because))
        return pd.DataFrame(records, columns=RECOMMENDATION_COLUMNS)

    def similar_products(self, k: int = 5, min_shared: int = 5) -> pd.DataFrame:
        """For each product on sale, the products its buyers also buy."""
        names = self.names.to_numpy()
        records = []
        for product in np.flatnonzero(self.recent_buyers > 0):
            row = self.similarity[product]
            shared = self.shared[product, row.indices].toarray().ravel()
            keep = (shared >= min_shared) & (self.recent_buyers[row.indices] > 0)
            others, scores, shared = row.indices[keep], row.data[keep], shared[keep]
            for rank, best in enumerate(np.argsort(-scores, kind="stable")[:k], start=1):
                records.append((self.products[product], names[product], rank,
                                self.products[others[best]], names[others[best]], int(shared[best])))
        return pd.DataFrame(records, columns=SIMILAR_COLUMNS)


def _ranking_scores(picks: np.ndarray, wanted: np.ndarray) -> dict[str, float]:
    hits = np.take_along_axis(wanted, picks, axis=1)
    possible = np.minimum(wanted.sum(axis=1), picks.shape[1])
    return {"HitRate": float(hits.any(axis=1).mean()), "Precision": float(hits.mean()),
            "Recall": float((hits.sum(axis=1) / possible).mean())}


def evaluate_at(
    ledger: pd.DataFrame, cutoff: pd.Timestamp, horizon_days: int = 90, k: int = TOP_K
) -> pd.DataFrame:
    """Compare picks made at `cutoff` with new products bought afterwards.

    Counts customers who bought at least one product for the first time in the
    window. Buying the same thing again is not a success: it needs no suggestion.
    """
    history = as_of(ledger, cutoff)
    model = ProductRecommender.fit(history, cutoff)
    end = cutoff + pd.Timedelta(days=horizon_days)
    later = ledger[(ledger["InvoiceDate"] > cutoff) & (ledger["InvoiceDate"] <= end)]
    if "CancelledAt" in later.columns:
        later = later[later["CancelledAt"].isna()]
    rows = model.customers.get_indexer(later["CustomerID"])
    columns = model.products.get_indexer(later["StockCode"])
    known = (rows >= 0) & (columns >= 0)
    wanted = sparse.csr_matrix(
        (np.ones(known.sum()), (rows[known], columns[known])), shape=model.bought.shape).sign()
    wanted = (wanted - wanted.multiply(model.bought)).tocsr()
    wanted.eliminate_zeros()
    buyers = np.flatnonzero(np.diff(wanted.indptr))
    if not len(buyers):
        return pd.DataFrame()
    truth = np.asarray(wanted[buyers].todense()) > 0

    picks, _ = model.top(model.customers[buyers].to_numpy(), k)
    popular = np.tile(model.recent_buyers.astype(float), (len(buyers), 1))
    popular[model.bought[buyers].nonzero()] = -1.0
    best_sellers = np.argsort(-popular, axis=1, kind="stable")[:, :picks.shape[1]]
    results = []
    for name, chosen in (("Similar products", picks), ("Best sellers", best_sellers)):
        results.append({
            "Cutoff": cutoff, "Method": name, "Customers": len(buyers),
            **_ranking_scores(chosen, truth),
            "ProductsShown": len(np.unique(chosen)) / max((model.recent_buyers > 0).sum(), 1),
        })
    return pd.DataFrame(results)
