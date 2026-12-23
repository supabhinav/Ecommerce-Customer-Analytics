"""Build the order worker, and run it as its own process.

    python -m src.worker        (from the project folder)

Set RUN_ORDER_WORKER=false on the API when running this separately. To run it on
several machines, give them all the same ORDERS_DATABASE_URL. Without one, the
API and worker must share LIVE_ORDERS_PATH on one machine.
"""

from __future__ import annotations

import signal

import pandas as pd

from src.analytics_store import ORDER_HISTORY, AnalyticsAggregates
from src.config import Settings, get_settings
from src.live_orders import LiveFeatureBuilder, LiveOrderStore, OrderWorker
from src.logging_config import configure_logging, get_logger

logger = get_logger(__name__)


def build_order_store(settings: Settings) -> LiveOrderStore:
    if settings.orders_database_url:
        # Imported here so that running on SQLite does not need the Postgres driver.
        from src.postgres_orders import PostgresOrderStore

        return PostgresOrderStore(
            settings.orders_database_url.get_secret_value(),
            max_waiting=settings.max_waiting_orders)
    return LiveOrderStore(settings.live_orders_path, max_waiting=settings.max_waiting_orders)


def build_order_worker(settings: Settings, store: LiveOrderStore) -> OrderWorker:
    directory = settings.analytics_store_path
    data_ends = pd.Timestamp(AnalyticsAggregates(directory).kpis()["date_max"])
    return OrderWorker(store, LiveFeatureBuilder(directory / ORDER_HISTORY, data_ends))


def main() -> None:
    settings = get_settings()
    configure_logging(level=settings.log_level, log_format=settings.log_format)
    store = build_order_store(settings)
    worker = build_order_worker(settings, store)
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: worker.request_stop())
    logger.info("Order worker started")
    worker.run()
    store.close()
    logger.info("Order worker stopped")


if __name__ == "__main__":
    main()
