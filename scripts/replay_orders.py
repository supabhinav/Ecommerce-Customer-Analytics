"""Load test: send realistic orders to a running API and measure how it copes.

    python scripts/replay_orders.py --orders 500

Copies real past orders, gives them new ids and today's date, and sends them to
the API. The key is read from ORDERS_API_KEY. Use it on a test copy only: the
orders change the live features of real customer ids.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd

HISTORY = Path(__file__).resolve().parents[1] / "project" / "feature_store" / "order_history.parquet"


def sample_orders(count: int, seed: int = 0) -> list[dict]:
    lines = pd.read_parquet(HISTORY)
    chosen = lines["Invoice"].drop_duplicates().sample(count, random_state=seed)
    run, now = uuid.uuid4().hex[:8], datetime.now(timezone.utc).isoformat()
    groups = lines[lines["Invoice"].isin(chosen)].groupby("Invoice")
    return [{
        "order_id": f"replay-{run}-{number}", "customer_id": int(order["CustomerID"].iloc[0]),
        "ordered_at": now, "country": order["Country"].iloc[0],
        "items": [
            {"stock_code": row.StockCode, "quantity": int(row.Quantity),
             "unit_price": round(row.TotalAmount / row.Quantity, 4)}
            for row in order.head(500).itertuples()
        ],
    } for number, (_, order) in enumerate(groups)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Load test order intake")
    parser.add_argument("--url", default="http://localhost:8000/v1")
    parser.add_argument("--orders", type=int, default=500)
    parser.add_argument("--senders", type=int, default=8)
    parser.add_argument("--wait", type=float, default=120.0, help="Seconds to let the queue empty")
    args = parser.parse_args()
    key = os.environ.get("ORDERS_API_KEY")
    if not key:
        sys.exit("Set ORDERS_API_KEY to the key the API uses.")

    # Reading the queue's progress needs a client key when the API has any.
    reader = {"X-API-Key": os.environ["API_KEY"]} if os.environ.get("API_KEY") else {}

    orders = sample_orders(args.orders)
    with httpx.Client(base_url=args.url, headers={"X-API-Key": key}, timeout=30.0) as client:
        def send(order: dict) -> tuple[int, float]:
            started = time.perf_counter()
            status = client.post("/orders", json=order).status_code
            return status, (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        with ThreadPoolExecutor(args.senders) as pool:
            results = list(pool.map(send, orders))
        sending = time.perf_counter() - started
        times = pd.Series([milliseconds for _, milliseconds in results])
        print(f"Responses: {dict(Counter(status for status, _ in results))}")
        print(f"Accepted {len(orders) / sending:.0f} orders/s, "
              f"typical {times.median():.0f} ms, slowest 5% over {times.quantile(0.95):.0f} ms")

        while (stats := client.get("/metrics", headers=reader).json()["orders"])["waiting"]:
            if time.perf_counter() - started > args.wait:
                sys.exit(f"Still waiting after {args.wait:.0f} s: {stats}")
            time.sleep(0.25)
        total = time.perf_counter() - started
    print(f"All features updated {total:.1f} s after the first order "
          f"({len(orders) / total:.0f} orders/s end to end)")
    print(f"Queue: {stats}")
    refused = [status for status, _ in results if status not in (200, 202)]
    if refused or stats["failed"]:
        sys.exit(f"{len(refused)} orders refused, {stats['failed']} failed")


if __name__ == "__main__":
    main()
