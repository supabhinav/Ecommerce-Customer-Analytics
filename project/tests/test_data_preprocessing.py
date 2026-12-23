"""Tests for the raw-data cleaning stage."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_preprocessing import (
    RAW_COLUMNS,
    as_of,
    build_ledger,
    clean_transactions,
    ledger_path_for,
    load_ledger,
    load_raw_data,
    net_transactions,
    run_preprocessing,
)


def test_drops_rows_missing_customer_id(raw_transactions):
    cleaned = clean_transactions(raw_transactions)
    assert "A2" not in set(cleaned["Invoice"])


def test_drops_returns_and_zero_priced_rows(raw_transactions):
    cleaned = clean_transactions(raw_transactions)
    invoices = set(cleaned["Invoice"])

    assert "A3" not in invoices, "negative quantity (return) must be removed"
    assert "A4" not in invoices, "zero-price row must be removed"
    assert (cleaned["Quantity"] > 0).all()
    assert (cleaned["Price"] > 0).all()


def test_drops_unparseable_dates(raw_transactions):
    cleaned = clean_transactions(raw_transactions)
    assert "A5" not in set(cleaned["Invoice"])
    assert cleaned["InvoiceDate"].notna().all()


def test_keeps_valid_rows_and_fills_missing_description(raw_transactions):
    cleaned = clean_transactions(raw_transactions)
    invoices = set(cleaned["Invoice"])

    assert invoices == {"A1", "A6"}
    assert cleaned.loc[cleaned["Invoice"] == "A6", "Description"].iloc[0] == "Unknown"


def test_derives_total_amount_and_integer_customer_id(raw_transactions):
    cleaned = clean_transactions(raw_transactions)
    row = cleaned.loc[cleaned["Invoice"] == "A1"].iloc[0]

    assert row["TotalAmount"] == pytest.approx(10.0)  # 2 x 5.0
    assert row["CustomerID"] == 1001
    assert pd.api.types.is_integer_dtype(cleaned["CustomerID"])


def test_load_raw_data_rejects_missing_columns(tmp_path):
    incomplete = tmp_path / "bad.csv"
    pd.DataFrame({"Invoice": ["A1"], "Quantity": [1]}).to_csv(incomplete, index=False)

    with pytest.raises(ValueError, match="Missing expected columns"):
        load_raw_data(incomplete)


def test_load_raw_data_accepts_full_schema(tmp_path, raw_transactions):
    path = tmp_path / "ok.csv"
    raw_transactions.to_csv(path, index=False)

    loaded = load_raw_data(path)
    assert all(column in loaded.columns for column in RAW_COLUMNS)


# --- cancellations, repeated exports and non-product lines -------------------


def _raw(invoice, code, quantity, date, price=1.0, customer=1.0):
    return {
        "Invoice": invoice, "StockCode": code, "Description": code, "Quantity": quantity,
        "InvoiceDate": date, "Price": price, "Customer ID": customer,
        "Country": "United Kingdom",
    }


def test_fully_cancelled_order_leaves_no_revenue():
    """The 80,995-unit order pattern: bought, then cancelled minutes later."""
    raw = pd.DataFrame([
        _raw("1", "SKU1", 2, "2011-05-01 10:00"),
        _raw("2", "SKU2", 80995, "2011-12-09 09:15", price=2.08),
        _raw("C3", "SKU2", -80995, "2011-12-09 09:27", price=2.08),
    ])
    ledger, quality = build_ledger(raw)

    assert net_transactions(ledger)["Invoice"].tolist() == ["1"]
    # The order must be recognised and reversed, not merely lost on the way.
    assert quality["cancelled_revenue"] == pytest.approx(80995 * 2.08)
    assert quality["net_revenue"] == pytest.approx(2.0)


def test_partial_cancellation_keeps_the_rest():
    raw = pd.DataFrame([
        _raw("1", "SKU1", 10, "2011-01-01", price=3.0),
        _raw("C2", "SKU1", -4, "2011-01-02", price=3.0),
    ])
    ledger, quality = build_ledger(raw)

    assert net_transactions(ledger)["Quantity"].tolist() == [6]
    assert quality["cancelled_revenue"] == pytest.approx(12.0)
    assert quality["net_revenue"] == pytest.approx(18.0)


def test_cancellation_never_reverses_a_later_purchase_or_another_customer():
    raw = pd.DataFrame([
        _raw("C1", "SKU1", -5, "2011-01-01"),
        _raw("2", "SKU1", 5, "2011-02-01"),
        _raw("3", "SKU1", 5, "2010-12-01", customer=2.0),
    ])
    ledger, quality = build_ledger(raw)

    assert net_transactions(ledger)["Quantity"].sum() == 10
    assert quality["cancelled_units_unmatched"] == 5


def test_cancellation_prefers_the_exact_quantity_then_the_most_recent():
    raw = pd.DataFrame([
        _raw("old-exact", "SKU1", 10, "2011-01-01"),
        _raw("recent", "SKU1", 3, "2011-01-05"),
        _raw("C1", "SKU1", -10, "2011-01-06"),
        _raw("older", "SKU2", 7, "2011-01-01"),
        _raw("newer", "SKU2", 7, "2011-01-05"),
        _raw("C2", "SKU2", -9, "2011-01-06"),
    ])
    net = clean_transactions(raw).set_index("Invoice")["Quantity"]

    assert net.to_dict() == {"recent": 3, "older": 5}


def test_as_of_does_not_reveal_a_later_cancellation():
    raw = pd.DataFrame([
        _raw("1", "SKU1", 10, "2011-01-01"),
        _raw("C2", "SKU1", -10, "2011-03-01"),
    ])
    ledger, _ = build_ledger(raw)

    assert as_of(ledger, pd.Timestamp("2011-02-01"))["Quantity"].sum() == 10
    assert as_of(ledger, pd.Timestamp("2011-03-01")).empty


def test_repeated_export_is_removed_but_repeated_scans_are_kept():
    invoice = [_raw("1", "SKU1", 1, "2010-12-01"), _raw("1", "SKU1", 1, "2010-12-01")]
    raw = pd.DataFrame(invoice + [_raw("2", "SKU2", 1, "2010-12-02")] + invoice)

    cleaned = clean_transactions(raw)
    assert sorted(cleaned["Invoice"]) == ["1", "1", "2"]


def test_repeat_scans_are_kept_when_other_rows_sit_between_them():
    """Seen in the real file: lines of one order are not always adjacent."""
    raw = pd.DataFrame([
        _raw("1", "SKU1", 1, "2009-12-04"),
        _raw("2", "SKU2", 1, "2009-12-04"),
        _raw("1", "SKU1", 1, "2009-12-04"),
    ])
    assert len(clean_transactions(raw)) == 3


def test_charges_are_removed_and_product_codes_are_kept():
    codes = ["POST", "M", "m", "TEST001", "gift_0001_20", "85123A", "DCGS0076", "PADS"]
    raw = pd.DataFrame([_raw(str(i), c, 1, "2011-01-01") for i, c in enumerate(codes)])

    assert sorted(clean_transactions(raw)["StockCode"]) == ["85123A", "DCGS0076", "PADS"]


def test_run_preprocessing_round_trips_the_ledger(tmp_path):
    raw = pd.DataFrame([
        _raw("1", "00123", 10, "2011-01-01"),
        _raw("C2", "00123", -4, "2011-01-02"),
    ])
    raw.to_csv(tmp_path / "raw.csv", index=False)
    output = tmp_path / "processed.csv"
    clean, _ = run_preprocessing(tmp_path / "raw.csv", output)

    ledger = load_ledger(ledger_path_for(output))
    assert ledger["StockCode"].unique().tolist() == ["00123"]
    assert ledger["CancelledAt"].notna().sum() == 1
    assert net_transactions(ledger)["TotalAmount"].sum() == clean["TotalAmount"].sum() == 6
    assert (tmp_path / "data_quality.json").exists()
