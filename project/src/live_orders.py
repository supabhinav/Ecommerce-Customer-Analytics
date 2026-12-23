"""Accept new orders and keep customer features current between batch builds.

An order is written to a durable queue and acknowledged straight away. A worker
then rebuilds that customer's features from their full history plus every live
order, using the same function as the batch build, so live and trained features
cannot drift apart. Predictions read the live row when there is one.

Delivery is at least once. That is safe because an order id is stored only once
and features are always rebuilt from scratch rather than added to.

The queue is SQLite by default: enough for one machine, with nothing to set up.
`postgres_orders` puts the same queue on Postgres, for several machines.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.feature_engineering import build_customer_aggregates
from src.feature_store import FeatureStore
from src.logging_config import get_logger

logger = get_logger(__name__)

HISTORY_COLUMNS = [
    "CustomerID", "Invoice", "StockCode", "Quantity", "InvoiceDate", "TotalAmount", "Country",
]
_DATES = ("FirstPurchaseDate", "LastPurchaseDate")
SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    seq {sequence} PRIMARY KEY{autoincrement},
    order_id TEXT NOT NULL UNIQUE,
    customer_id BIGINT NOT NULL,
    ordered_at TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    received_at DOUBLE PRECISION NOT NULL,
    ready_at DOUBLE PRECISION NOT NULL,
    done_at DOUBLE PRECISION,
    error TEXT
);
CREATE INDEX IF NOT EXISTS orders_ready ON orders (status, ready_at);
CREATE INDEX IF NOT EXISTS orders_customer ON orders (customer_id);
CREATE TABLE IF NOT EXISTS live_features (
    customer_id BIGINT PRIMARY KEY,
    features TEXT NOT NULL,
    last_seq BIGINT NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL
);
"""


class OrderConflictError(ValueError):
    """The order id was already used for different contents."""


class QueueFullError(RuntimeError):
    """Too many orders are waiting. The sender should retry later."""


@dataclass(frozen=True)
class Job:
    """One order leased to a worker."""

    seq: int
    order_id: str
    customer_id: int
    attempts: int


class LiveOrderStore:
    """Durable order queue and the live customer features built from it."""

    # What the database raises when it cannot be reached or is too busy.
    unavailable: tuple[type[Exception], ...] = (sqlite3.Error,)
    # Added to the query that picks jobs, where several workers can pick at once.
    _skip_taken = ""

    def __init__(
        self, path: Path, *, max_waiting: int = 10_000, max_attempts: int = 5,
        lease_seconds: float = 60.0, clock: Callable[[], float] = time.time,
    ) -> None:
        self._path = path
        self._set_limits(max_waiting, max_attempts, lease_seconds, clock)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            # Lets predictions read while an order is being written.
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA.format(sequence="INTEGER", autoincrement=" AUTOINCREMENT"))

    def _set_limits(
        self, max_waiting: int, max_attempts: int, lease_seconds: float,
        clock: Callable[[], float],
    ) -> None:
        self._max_waiting = max_waiting
        self._max_attempts = max_attempts
        self._lease_seconds = lease_seconds
        self._clock = clock

    def close(self) -> None:
        """Release database connections. SQLite holds none between calls."""

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        # A connection per call keeps the store safe to share between threads.
        db = sqlite3.connect(self._path, timeout=10.0, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            yield db
        finally:
            db.close()

    @contextmanager
    def _write(self) -> Iterator[Any]:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")

    def _hold_customer(self, db: Any, customer_id: int) -> None:
        """Take turns storing one customer's orders. SQLite already has one writer."""

    # Receiving

    def accept(self, order: dict[str, Any]) -> bool:
        """Store an order. Returns False when this exact order is already stored."""
        payload = json.dumps(order, sort_keys=True)
        now = self._clock()
        with self._write() as db:
            self._hold_customer(db, order["customer_id"])
            if self._already_stored(db, order["order_id"], payload):
                return False
            waiting = db.execute(
                "SELECT COUNT(*) AS waiting FROM orders WHERE status IN ('pending', 'working')"
            ).fetchone()["waiting"]
            if waiting >= self._max_waiting:
                raise QueueFullError("Too many orders are waiting")
            stored = db.execute(
                "INSERT INTO orders "
                "(order_id, customer_id, ordered_at, payload, received_at, ready_at) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (order_id) DO NOTHING RETURNING seq",
                (order["order_id"], order["customer_id"], order["ordered_at"], payload, now, now),
            ).fetchone()
            # The same id can arrive at two machines at once. Only one is stored.
            return stored is not None or not self._already_stored(db, order["order_id"], payload)

    @staticmethod
    def _already_stored(db: Any, order_id: str, payload: str) -> bool:
        existing = db.execute(
            "SELECT payload FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        if existing and existing["payload"] != payload:
            raise OrderConflictError(
                f"Order {order_id} was already received with different contents")
        return existing is not None

    # Working through the queue

    def claim(self, limit: int = 1) -> list[Job]:
        """Lease the oldest ready orders, including any whose worker disappeared."""
        now = self._clock()
        with self._write() as db:
            # Counted when claimed, so an order that crashes the worker still runs out.
            db.execute(
                "UPDATE orders SET status = 'failed', error = COALESCE(error, 'Worker stopped') "
                "WHERE status = 'working' AND ready_at <= ? AND attempts >= ?",
                (now, self._max_attempts))
            rows = db.execute(
                "UPDATE orders SET status = 'working', attempts = attempts + 1, ready_at = ? "
                "WHERE seq IN (SELECT seq FROM orders WHERE status IN ('pending', 'working') "
                f"AND ready_at <= ? ORDER BY seq LIMIT ? {self._skip_taken}) "
                "RETURNING seq, order_id, customer_id, attempts",
                (now + self._lease_seconds, now, limit)).fetchall()
        return sorted((Job(row["seq"], row["order_id"], row["customer_id"], row["attempts"])
                       for row in rows), key=lambda job: job.seq)

    def orders_for(self, customer_id: int) -> tuple[list[dict[str, Any]], int]:
        """A customer's usable live orders, and the newest sequence number among them."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT seq, payload FROM orders WHERE customer_id = ? AND status != 'failed' "
                "ORDER BY seq", (customer_id,)).fetchall()
        return [json.loads(row["payload"]) for row in rows], rows[-1]["seq"] if rows else 0

    def newest_order(self) -> pd.Timestamp | None:
        """Date of the latest usable live order from anyone."""
        with self._connect() as db:
            newest = db.execute(
                "SELECT MAX(ordered_at) AS newest FROM orders WHERE status != 'failed'"
            ).fetchone()["newest"]
        return pd.Timestamp(newest) if newest else None

    def complete(self, customer_id: int, features: dict[str, Any], last_seq: int) -> None:
        """Save features and finish every order they include, in one transaction."""
        now = self._clock()
        with self._write() as db:
            # A slower worker holding an older view must not overwrite a newer one.
            db.execute(
                "INSERT INTO live_features VALUES (?, ?, ?, ?) ON CONFLICT (customer_id) "
                "DO UPDATE SET features = excluded.features, last_seq = excluded.last_seq, "
                "updated_at = excluded.updated_at WHERE excluded.last_seq >= live_features.last_seq",
                (customer_id, json.dumps(features), last_seq, now))
            db.execute(
                "UPDATE orders SET status = 'done', done_at = ?, error = NULL "
                "WHERE customer_id = ? AND seq <= ? AND status IN ('pending', 'working')",
                (now, customer_id, last_seq))

    def fail(self, job: Job, error: str) -> None:
        """Retry later, waiting longer each time, or give up after the last attempt."""
        status = "failed" if job.attempts >= self._max_attempts else "pending"
        with self._write() as db:
            db.execute(
                "UPDATE orders SET status = ?, ready_at = ?, error = ? "
                "WHERE seq = ? AND status = 'working' AND attempts = ?",
                (status, self._clock() + 2.0 ** job.attempts, error[:500], job.seq, job.attempts))

    # Reading

    def status(self, order_id: str) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT order_id, customer_id, status, attempts, error FROM orders "
                "WHERE order_id = ?", (order_id,)).fetchone()
        return dict(row) if row else None

    def features(self, customer_id: int | None = None) -> pd.DataFrame:
        """Live feature rows, for one customer or all of them."""
        query, values = "SELECT features FROM live_features", ()
        if customer_id is not None:
            query, values = f"{query} WHERE customer_id = ?", (int(customer_id),)
        with self._connect() as db:
            rows = [json.loads(row["features"]) for row in db.execute(query, values).fetchall()]
        frame = pd.DataFrame(rows)
        for column in _DATES:
            if column in frame:
                frame[column] = pd.to_datetime(frame[column])
        return frame

    def stats(self) -> dict[str, Any]:
        """Queue health: how much is waiting, for how long, and what has failed."""
        with self._connect() as db:
            counts = {row["status"]: row["orders"] for row in db.execute(
                "SELECT status, COUNT(*) AS orders FROM orders GROUP BY status").fetchall()}
            oldest = db.execute(
                "SELECT MIN(received_at) AS oldest FROM orders "
                "WHERE status IN ('pending', 'working')").fetchone()["oldest"]
            delays = [row["delay"] for row in db.execute(
                "SELECT done_at - received_at AS delay FROM orders WHERE status = 'done' "
                "ORDER BY seq DESC LIMIT 1000").fetchall()]
        return {
            "waiting": counts.get("pending", 0) + counts.get("working", 0),
            "done": counts.get("done", 0), "failed": counts.get("failed", 0),
            "oldest_waiting_seconds": round(self._clock() - oldest, 2) if oldest else 0.0,
            "p95_delay_seconds": round(float(pd.Series(delays).quantile(0.95)), 3)
            if delays else None,
        }


class LiveFeatureBuilder:
    """Rebuild customers' features from batch history plus live orders."""

    def __init__(self, history_path: Path, data_ends: pd.Timestamp) -> None:
        self._history_path = history_path
        self._data_ends = data_ends

    def build(
        self, live: dict[int, list[dict[str, Any]]], newest_order: pd.Timestamp | None = None
    ) -> dict[int, dict[str, Any]]:
        """Features per customer. A batch costs little more than one customer.

        Recency is measured from the end of the batch data, or from the newest
        live order if that is later, so every customer shares one calendar.
        """
        if not self._history_path.exists():
            raise FileNotFoundError(
                f"{self._history_path} not found. Run project/src/build_feature_store.py")
        history = pd.read_parquet(self._history_path, filters=[("CustomerID", "in", list(live))])
        # After a batch rebuild the history may already contain some live orders.
        known = set(history["Invoice"])
        lines = pd.DataFrame([
            {"CustomerID": customer_id, "Invoice": order["order_id"],
             "StockCode": item["stock_code"], "Quantity": float(item["quantity"]),
             "InvoiceDate": pd.Timestamp(order["ordered_at"]),
             "TotalAmount": item["quantity"] * item["unit_price"], "Country": order["country"]}
            for customer_id, orders in live.items() for order in orders
            if order["order_id"] not in known for item in order["items"]
        ], columns=HISTORY_COLUMNS)
        combined = pd.concat(
            [frame for frame in (history, lines) if not frame.empty], ignore_index=True)
        now = max(self._data_ends, combined["InvoiceDate"].max(), newest_order or self._data_ends)
        table = build_customer_aggregates(combined, now + pd.Timedelta(days=1))
        return {
            int(row["CustomerID"]): {
                name: value.isoformat() if name in _DATES
                else value.item() if hasattr(value, "item") else value
                for name, value in row.items()
            }
            for _, row in table.iterrows()
        }


class OrderWorker:
    """Background loop that turns queued orders into live features."""

    def __init__(
        self, store: LiveOrderStore, builder: LiveFeatureBuilder, *,
        batch_size: int = 100, idle_seconds: float = 0.5,
    ) -> None:
        self._store = store
        self._builder = builder
        self._batch_size = batch_size
        self._idle_seconds = idle_seconds
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None

    def run_once(self) -> bool:
        """Handle a batch of orders. Returns False when nothing is ready."""
        jobs = self._store.claim(self._batch_size)
        if not jobs:
            return False
        by_customer: dict[int, list[Job]] = {}
        for job in jobs:
            by_customer.setdefault(job.customer_id, []).append(job)
        try:
            self._update(list(by_customer))
        except Exception:  # noqa: BLE001 - find the bad order without losing the rest
            for customer_id, customer_jobs in by_customer.items():
                try:
                    self._update([customer_id])
                except Exception as exc:  # noqa: BLE001
                    logger.exception("Orders failed", extra={"customer_id": customer_id})
                    for job in customer_jobs:
                        self._store.fail(job, f"{type(exc).__name__}: {exc}")
        return True

    def _update(self, customer_ids: list[int]) -> None:
        live, last_seq = {}, {}
        for customer_id in customer_ids:
            live[customer_id], last_seq[customer_id] = self._store.orders_for(customer_id)
        features = self._builder.build(live, self._store.newest_order())
        for customer_id in customer_ids:
            self._store.complete(customer_id, features[customer_id], last_seq[customer_id])

    def run(self) -> None:
        while not self._stopping.is_set():
            try:
                worked = self.run_once()
            except self._store.unavailable:
                logger.exception("Order queue unavailable, retrying")
                worked = False
            if not worked:
                self._stopping.wait(self._idle_seconds)

    def start(self) -> None:
        self._thread = threading.Thread(target=self.run, name="order-worker", daemon=True)
        self._thread.start()

    def request_stop(self) -> None:
        self._stopping.set()

    def stop(self) -> None:
        """Finish the current order, then stop. Anything unfinished stays queued."""
        self.request_stop()
        if self._thread is not None:
            self._thread.join(timeout=10.0)


class LiveFeatureStore(FeatureStore):
    """The batch feature table with live rows on top."""

    def __init__(self, path: Path, orders: LiveOrderStore) -> None:
        super().__init__(path)
        self._orders = orders

    def get_customer(self, customer_id: int) -> pd.Series:
        live = self._orders.features(customer_id)
        return super().get_customer(customer_id) if live.empty else live.iloc[0]

    def frame(self) -> pd.DataFrame:
        batch, live = super().frame(), self._orders.features()
        if live.empty:
            return batch
        kept = batch[~batch["CustomerID"].isin(live["CustomerID"])]
        return pd.concat([kept, live[batch.columns]], ignore_index=True)

    def customer_ids(self) -> list[int]:
        known = super().customer_ids()
        live = self._orders.features()
        new = [] if live.empty else sorted(set(live["CustomerID"].astype(int)) - set(known))
        return known + new


def write_order_history(transactions: pd.DataFrame, path: Path) -> None:
    """Save the order lines live features are rebuilt from, sorted for fast lookup."""
    lines = transactions[HISTORY_COLUMNS].sort_values(["CustomerID", "InvoiceDate"], kind="stable")
    lines = lines.astype({"CustomerID": "int64", "Invoice": str, "StockCode": str})
    lines.to_parquet(path, index=False, row_group_size=20_000, compression="zstd")
