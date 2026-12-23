"""SQL warehouse: load the cleaned orders, model them, check them, answer questions.

    python -m src.warehouse        (from the project folder)

All the logic is in `project/sql`: `model` makes a star schema, `checks` must
return no rows, and each file in `reports` answers one business question. The
same SQL runs on SQLite, which needs no setup, and on Postgres when
WAREHOUSE_URL is set.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import PROJECT_ROOT
from src.logging_config import get_logger

logger = get_logger(__name__)

SQL_DIR = PROJECT_ROOT / "sql"
SQL_REPORTS = "sql_reports.json"


@dataclass(frozen=True)
class Report:
    """One business question and the SQL that answers it."""

    name: str
    title: str
    question: str
    sql: str
    chart: tuple[str, str] | None = None


def load_reports(directory: Path = SQL_DIR / "reports") -> list[Report]:
    """Read every report, taking its title and question from the comments on top."""
    reports = []
    for path in sorted(directory.glob("*.sql")):
        lines = path.read_text(encoding="utf-8").splitlines()
        header = dict(line[3:].split(": ", 1) for line in lines if line.startswith("-- ")
                      and line[3:].split(":")[0] in ("Title", "Question", "Chart"))
        chart = header.get("Chart")
        reports.append(Report(
            name=path.stem.split("_", 1)[1], title=header["Title"], question=header["Question"],
            sql="\n".join(line for line in lines if not line.startswith(
                ("-- Title:", "-- Question:", "-- Chart:"))),
            chart=tuple(chart.split(", ")) if chart else None))  # type: ignore[arg-type]
    return reports


def connect(url: str | None = None) -> Any:
    """Postgres for a postgresql:// address, otherwise SQLite in memory."""
    if url:
        import psycopg

        return psycopg.connect(url)
    return sqlite3.connect(":memory:")


def _run_script(db: Any, sql: str) -> None:
    if isinstance(db, sqlite3.Connection):
        db.executescript(sql)
    else:
        db.execute(sql)


def _staged(ledger: pd.DataFrame) -> pd.DataFrame:
    """Ledger rows in the shape of stg_order_lines."""
    rows = ledger.sort_values("InvoiceDate", kind="stable").reset_index(drop=True)
    return pd.DataFrame({
        "line_id": rows.index, "invoice": rows["Invoice"].astype(str),
        "stock_code": rows["StockCode"].astype(str), "description": rows["Description"],
        "quantity": rows["Quantity"].astype(float),
        "order_date": rows["InvoiceDate"].dt.strftime("%Y-%m-%d"),
        "customer_id": rows["CustomerID"].astype("int64"), "country": rows["Country"],
        "amount": rows["TotalAmount"].astype(float),
        "days_to_cancel": (rows["CancelledAt"] - rows["InvoiceDate"]).dt.total_seconds() / 86400,
    })


def _calendar(dates: pd.Series) -> pd.DataFrame:
    days = pd.Series(pd.date_range(dates.min().normalize(), dates.max().normalize()))
    months = days.dt.to_period("M")
    last_day = days.iloc[-1]
    finished = months.dt.end_time.dt.normalize() <= last_day
    return pd.DataFrame({
        "order_date": days.dt.strftime("%Y-%m-%d"), "day_number": range(len(days)),
        "month_index": days.dt.year * 12 + days.dt.month,
        "month_start": months.dt.start_time.dt.strftime("%Y-%m-%d"),
        "is_complete_month": finished.astype(int),
    })


def _insert(db: Any, table: str, frame: pd.DataFrame) -> None:
    columns = ", ".join(frame.columns)
    clean = frame.astype(object).where(frame.notna(), None)
    rows = clean.itertuples(index=False, name=None)
    if isinstance(db, sqlite3.Connection):
        marks = ", ".join("?" * len(frame.columns))
        db.executemany(f"INSERT INTO {table} ({columns}) VALUES ({marks})", rows)
        return
    with db.cursor() as cursor, cursor.copy(f"COPY {table} ({columns}) FROM STDIN") as copy:
        for row in rows:
            copy.write_row(row)


def _query(db: Any, sql: str) -> pd.DataFrame:
    cursor = db.execute(sql)
    rows = [[float(value) if isinstance(value, Decimal)
             else str(value) if hasattr(value, "isoformat") else value for value in row]
            for row in cursor.fetchall()]
    return pd.DataFrame(rows, columns=[column[0] for column in cursor.description])


def build(db: Any, ledger: pd.DataFrame) -> None:
    """Load and model the orders. Raises ValueError if any check finds a problem."""
    tables, transform = sorted((SQL_DIR / "model").glob("*.sql"))
    _run_script(db, tables.read_text(encoding="utf-8"))
    _insert(db, "dim_date", _calendar(ledger["InvoiceDate"]))
    _insert(db, "stg_order_lines", _staged(ledger))
    _run_script(db, transform.read_text(encoding="utf-8"))
    broken = {path.stem: len(rows) for path in sorted((SQL_DIR / "checks").glob("*.sql"))
              if len(rows := _query(db, path.read_text(encoding="utf-8")))}
    if broken:
        raise ValueError(f"Warehouse checks failed (rows at fault): {broken}")
    db.commit()


def run_reports(db: Any) -> dict[str, pd.DataFrame]:
    return {report.name: _query(db, report.sql) for report in load_reports()}


def build_reports(ledger: pd.DataFrame, output_dir: Path, url: str | None = None) -> None:
    """Build the warehouse and save every answer for the dashboard."""
    with closing(connect(url)) as db:
        build(db, ledger)
        answers = run_reports(db)
    saved = {name: json.loads(frame.to_json(orient="split", index=False, double_precision=6))
             for name, frame in answers.items()}
    (output_dir / SQL_REPORTS).write_text(json.dumps(saved), encoding="utf-8")
    logger.info("SQL reports built", extra={"reports": len(saved)})


def read_reports(directory: Path) -> dict[str, pd.DataFrame]:
    """The saved answers, by report name."""
    path = directory / SQL_REPORTS
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found. Run python -m src.warehouse")
    saved = json.loads(path.read_text(encoding="utf-8"))
    return {name: pd.DataFrame(table["data"], columns=table["columns"])
            for name, table in saved.items()}


def main() -> None:
    from src.config import get_settings
    from src.data_preprocessing import ledger_path_for, load_ledger

    settings = get_settings()
    build_reports(load_ledger(ledger_path_for(settings.data_path)),
                  settings.analytics_store_path, os.environ.get("WAREHOUSE_URL"))
    for report in load_reports():
        answer = read_reports(settings.analytics_store_path)[report.name]
        print(f"\n{report.title}: {report.question}\n{answer.to_string(index=False)}")


if __name__ == "__main__":
    main()
