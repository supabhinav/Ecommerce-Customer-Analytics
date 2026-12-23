"""The live order queue on Postgres, so several machines can share it.

Same behaviour as the SQLite queue, with three differences. Workers skip orders
another worker has already picked, so adding workers adds speed. One customer's
orders are stored one at a time, so a worker never sees a later order without
the earlier one. And connections are reused, because opening one is slow.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from src.live_orders import SCHEMA, LiveOrderStore

# Any fixed number. Stops two processes creating the tables at the same moment.
_SETUP_LOCK = 7_201_133


class _Database:
    """Lets the shared queries keep SQLite's `?` placeholders."""

    def __init__(self, connection: psycopg.Connection) -> None:
        self._connection = connection

    def execute(self, query: str, values: tuple = ()) -> Any:
        return self._connection.execute(query.replace("?", "%s"), values)


class PostgresOrderStore(LiveOrderStore):
    """Order queue and live features in a shared Postgres database."""

    unavailable = (psycopg.Error,)
    _skip_taken = "FOR UPDATE SKIP LOCKED"

    def __init__(
        self, url: str, *, max_waiting: int = 10_000, max_attempts: int = 5,
        lease_seconds: float = 60.0, clock: Callable[[], float] = time.time,
        max_connections: int = 10,
    ) -> None:
        self._set_limits(max_waiting, max_attempts, lease_seconds, clock)
        self._pool = ConnectionPool(
            url, min_size=1, max_size=max_connections, timeout=10.0, open=True,
            kwargs={"row_factory": dict_row},
            # Replaces connections that broke, for example when Postgres restarted.
            check=ConnectionPool.check_connection)
        with self._pool.connection() as connection:
            connection.execute("SELECT pg_advisory_xact_lock(%s)", (_SETUP_LOCK,))
            connection.execute(SCHEMA.format(
                sequence="BIGINT GENERATED ALWAYS AS IDENTITY", autoincrement=""))

    def close(self) -> None:
        self._pool.close()

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        # Commits at the end, or rolls back if anything was raised.
        with self._pool.connection() as connection:
            yield _Database(connection)

    _write = _connect

    def _hold_customer(self, db: Any, customer_id: int) -> None:
        db.execute("SELECT pg_advisory_xact_lock(?)", (customer_id,))
