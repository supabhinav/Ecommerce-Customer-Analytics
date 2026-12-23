"""Live orders must never be lost, counted twice, or change how features are built."""

from __future__ import annotations

import time

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.dependencies import get_order_store, get_settings_dep
from src.api.orders import router
from src.config import Settings
from src.feature_engineering import build_customer_aggregates
from src.live_orders import (
    LiveFeatureBuilder,
    LiveFeatureStore,
    LiveOrderStore,
    OrderConflictError,
    OrderWorker,
    QueueFullError,
    write_order_history,
)

KEY = "test-key-for-orders-only"
LAST_DAY = pd.Timestamp("2011-01-01")


class Clock:
    now = 1_000.0

    def __call__(self) -> float:
        return self.now


def _order(order_id="N1", customer=1, date="2011-01-05T10:00:00", quantity=2, price=5.0) -> dict:
    return {"order_id": order_id, "customer_id": customer, "ordered_at": date,
            "country": "United Kingdom",
            "items": [{"stock_code": "SKU9", "quantity": quantity, "unit_price": price}]}


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def store(tmp_path, clock) -> LiveOrderStore:
    return LiveOrderStore(tmp_path / "live" / "orders.db", max_attempts=3, clock=clock)


@pytest.fixture
def builder(tmp_path, processed_transactions) -> LiveFeatureBuilder:
    write_order_history(processed_transactions, tmp_path / "history.parquet")
    return LiveFeatureBuilder(tmp_path / "history.parquet", LAST_DAY)


@pytest.fixture
def worker(store, builder) -> OrderWorker:
    return OrderWorker(store, builder)


def _drain(worker: OrderWorker) -> None:
    for _ in range(100):
        if not worker.run_once():
            return
    pytest.fail("The queue never emptied")


def test_live_features_equal_a_full_batch_rebuild(processed_transactions, store, tmp_path):
    """Whatever arrives live must give the numbers the models would train on."""
    cut = pd.Timestamp("2010-06-01")
    past = processed_transactions[processed_transactions["InvoiceDate"] <= cut]
    recent = processed_transactions[processed_transactions["InvoiceDate"] > cut]
    write_order_history(past, tmp_path / "past.parquet")
    for row in recent.sample(frac=1, random_state=3).itertuples():  # Out of order.
        store.accept({
            "order_id": row.Invoice, "customer_id": row.CustomerID,
            "ordered_at": row.InvoiceDate.isoformat(), "country": row.Country,
            "items": [{"stock_code": row.StockCode, "quantity": row.Quantity,
                       "unit_price": row.Price}]})
    _drain(OrderWorker(store, LiveFeatureBuilder(tmp_path / "past.parquet", LAST_DAY),
                       batch_size=4))

    batch = build_customer_aggregates(processed_transactions, LAST_DAY + pd.Timedelta(days=1))
    batch = batch[batch["CustomerID"].isin(recent["CustomerID"])]
    live = store.features()[batch.columns].sort_values("CustomerID")
    pd.testing.assert_frame_equal(
        live.reset_index(drop=True), batch.reset_index(drop=True), check_dtype=False)


def test_resending_an_order_changes_nothing(store, worker):
    assert store.accept(_order())
    _drain(worker)
    before = store.features(1)
    assert not store.accept(_order())
    _drain(worker)
    pd.testing.assert_frame_equal(store.features(1), before)
    assert before["Frequency"].iloc[0] == 3  # Two in history, one live.

    with pytest.raises(OrderConflictError):
        store.accept(_order(quantity=99))


def test_order_already_in_a_newer_batch_is_not_counted_twice(store, worker):
    store.accept(_order(order_id="INV-1a", date="2010-03-01T00:00:00"))
    _drain(worker)
    assert store.features(1)["Frequency"].iloc[0] == 2


def test_order_survives_a_worker_that_dies(store, worker, clock):
    store.accept(_order())
    assert store.claim()  # This worker never finishes.
    assert not worker.run_once()
    clock.now += 61
    _drain(worker)
    assert store.status("N1")["status"] == "done"


def test_order_that_always_kills_its_worker_is_given_up(store, clock):
    store.accept(_order())
    for _ in range(3):
        assert store.claim()
        clock.now += 61
    assert store.claim() == []
    assert store.status("N1")["status"] == "failed"


def test_one_bad_order_does_not_hold_up_the_rest(store, worker, clock):
    store.accept(_order("BAD", customer=1, date="not a date"))
    store.accept(_order("GOOD", customer=2))
    for _ in range(5):
        worker.run_once()
        clock.now += 60
    assert store.status("GOOD")["status"] == "done"
    bad = store.status("BAD")
    assert (bad["status"], bad["attempts"]) == ("failed", 3) and bad["error"]


def test_slower_worker_cannot_overwrite_newer_features(store, builder):
    store.accept(_order("N1"))
    old_orders, old_seq = store.orders_for(1)
    stale = builder.build({1: old_orders})[1]
    store.accept(_order("N2"))
    new_orders, new_seq = store.orders_for(1)
    store.complete(1, builder.build({1: new_orders})[1], new_seq)
    store.complete(1, stale, old_seq)
    assert store.features(1)["Frequency"].iloc[0] == 4


def test_full_queue_refuses_but_still_recognises_resends(tmp_path):
    store = LiveOrderStore(tmp_path / "small.db", max_waiting=1)
    store.accept(_order("N1"))
    assert not store.accept(_order("N1"))
    with pytest.raises(QueueFullError):
        store.accept(_order("N2"))


def test_predictions_read_live_rows_first(tmp_path, processed_transactions, store, worker):
    path = tmp_path / "features.parquet"
    build_customer_aggregates(processed_transactions).to_parquet(path, index=False)
    features = LiveFeatureStore(path, store)
    assert features.get_customer(1)["Frequency"] == 2
    store.accept(_order("N1", customer=1))
    store.accept(_order("N2", customer=500))
    _drain(worker)

    assert features.get_customer(1)["Frequency"] == 3
    assert features.get_customer(500)["Monetary"] == 10.0
    assert features.get_customer(2)["Frequency"] == 3  # Untouched, from the batch.
    assert features.customer_ids()[-1] == 500
    frame = features.frame()
    assert len(frame) == 13 and frame["CustomerID"].is_unique


@pytest.fixture
def client(store) -> TestClient:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_settings_dep] = lambda: Settings(orders_api_key=KEY)
    app.dependency_overrides[get_order_store] = lambda: store
    return TestClient(app, headers={"X-API-Key": KEY})


def _body(**changes) -> dict:
    return _order(date="2011-01-05T10:00:00+02:00") | changes


def test_api_accepts_once_and_reports_status(client, store):
    assert client.post("/orders", json=_body()).status_code == 202
    again = client.post("/orders", json=_body())
    assert (again.status_code, again.json()["result"]) == (200, "already_received")
    assert client.post("/orders", json=_body(country="France")).status_code == 409
    assert client.get("/orders/N1").json()["status"] == "pending"
    assert client.get("/orders/unknown").status_code == 404
    assert store.newest_order() == pd.Timestamp("2011-01-05 08:00")  # Stored in UTC.


@pytest.mark.parametrize("key", [None, "wrong"])
def test_api_needs_the_key(client, store, key):
    headers = {"X-API-Key": key or ""}
    assert client.post("/orders", json=_body(), headers=headers).status_code == 401
    assert client.get("/orders/N1", headers=headers).status_code == 401
    assert store.stats()["waiting"] == 0


def test_api_is_closed_when_no_key_is_configured(client):
    client.app.dependency_overrides[get_settings_dep] = lambda: Settings(orders_api_key=None)
    assert client.post("/orders", json=_body()).status_code == 503


def test_blank_key_is_off_and_short_key_is_refused():
    assert Settings(orders_api_key="").orders_api_key is None
    with pytest.raises(ValueError):
        Settings(orders_api_key="short")


@pytest.mark.parametrize("changes", [
    {"items": []}, {"customer_id": 0}, {"order_id": "a b"}, {"ordered_at": "2011-01-05T10:00:00"},
    {"ordered_at": "2999-01-01T00:00:00Z"}, {"surprise": 1},
    {"items": [{"stock_code": "A", "quantity": -1, "unit_price": 5}]},
])
def test_api_rejects_bad_orders(client, store, changes):
    assert client.post("/orders", json=_body(**changes)).status_code == 422
    assert store.stats()["waiting"] == 0


def test_worker_thread_starts_and_stops(tmp_path, builder):
    store = LiveOrderStore(tmp_path / "thread.db")
    worker = OrderWorker(store, builder, idle_seconds=0.01)
    worker.start()
    store.accept(_order())
    deadline = time.monotonic() + 10
    while store.status("N1")["status"] != "done" and time.monotonic() < deadline:
        time.sleep(0.02)
    worker.stop()
    assert store.status("N1")["status"] == "done"
