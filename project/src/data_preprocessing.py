# Data preprocessing pipeline for the Online Retail II dataset.


from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd


RAW_COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]


def load_raw_data(file_path: Path) -> pd.DataFrame:
    """Load raw Online Retail II data with tolerant CSV parsing.

    Args:
        file_path: Absolute or relative path to the CSV file.

    Returns:
        Raw dataframe with expected schema.
    """
    df = pd.read_csv(
        file_path,
        encoding="utf-8",
        engine="python",
        on_bad_lines="skip",
        # Identifiers, not numbers: parsing them would drop leading zeros.
        dtype={"Invoice": str, "StockCode": str},
    )
    missing_cols = [col for col in RAW_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")
    return df


# Stock codes that are charges, adjustments or test entries, not merchandise.
# An explicit list rather than a pattern: an unfamiliar code is kept, so a real
# product can never disappear silently.
NON_PRODUCT_CODES = frozenset({
    "POST", "DOT", "C2", "C3", "M", "D", "S", "B", "ADJUST", "ADJUST2",
    "BANK CHARGES", "AMAZONFEE", "CRUK",
})
NON_PRODUCT_PREFIXES = ("TEST", "GIFT_")

_LINE_KEY = [
    "Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID",
]


def drop_repeated_invoices(data: pd.DataFrame) -> pd.DataFrame:
    """Remove invoice lines that were exported twice.

    The source file joins two yearly extracts whose date ranges overlap. Rows are
    in date order within an extract, so a new one starts where the date steps
    back. A line is dropped only when an earlier extract already contains it.
    Identical lines within one extract are kept: scanning an item twice is
    normal at a till. `InvoiceDate` must already be parsed.
    """
    extract = (data["InvoiceDate"].ffill().diff() < pd.Timedelta(0)).cumsum().rename("_extract")
    occurrence = data.groupby([extract] + _LINE_KEY, dropna=False).cumcount()
    repeated = data[_LINE_KEY].assign(_occurrence=occurrence).duplicated()
    return data[~repeated]


def is_non_product(stock_codes: pd.Series) -> pd.Series:
    """True for postage, fees, manual adjustments, vouchers and test entries."""
    codes = stock_codes.astype(str).str.strip().str.upper()
    return codes.isin(NON_PRODUCT_CODES) | codes.str.startswith(NON_PRODUCT_PREFIXES)


def _match_cancellations(
    purchases: pd.DataFrame, cancellations: pd.DataFrame
) -> Tuple[pd.DataFrame, float]:
    """Attribute each cancelled unit to the purchase it reverses.

    The source has no link between the two, so a cancellation is matched to the
    same customer and stock code, never to a later purchase. A purchase with
    exactly the cancelled quantity wins; otherwise the most recent goes first.

    Returns the purchases, split so every row is either wholly kept
    (`CancelledAt` empty) or wholly cancelled, and the number of cancelled units
    with no purchase to match (typically bought before the data begins).
    """
    purchases = purchases.sort_values("InvoiceDate", kind="stable").reset_index(drop=True)
    remaining = purchases["Quantity"].to_numpy(dtype=float).copy()
    dates = purchases["InvoiceDate"].to_numpy()

    def keys(frame: pd.DataFrame) -> list:
        return list(zip(frame["CustomerID"], frame["StockCode"].str.strip().str.upper()))

    wanted = set(keys(cancellations))
    rows_by_key: dict = {}
    for position, key in enumerate(keys(purchases)):
        if key in wanted:
            rows_by_key.setdefault(key, []).append(position)

    cancellations = cancellations.sort_values("InvoiceDate", kind="stable")
    pieces: list = []
    unmatched = 0.0

    for key, cancelled_at, quantity in zip(
        keys(cancellations), cancellations["InvoiceDate"], cancellations["Quantity"]
    ):
        needed = float(-quantity)
        moment = cancelled_at.to_datetime64()
        candidates = [
            row for row in reversed(rows_by_key.get(key, []))
            if dates[row] <= moment and remaining[row] > 0
        ]
        # Stable sort: exact matches first, still most recent first within each.
        candidates.sort(key=lambda row: remaining[row] != needed)

        for row in candidates:
            taken = min(remaining[row], needed)
            remaining[row] -= taken
            needed -= taken
            pieces.append((row, taken, cancelled_at))
            if needed <= 0:
                break
        unmatched += needed

    kept = purchases.assign(Quantity=remaining, CancelledAt=pd.NaT)
    kept["CancelledAt"] = pd.to_datetime(kept["CancelledAt"])
    kept = kept[kept["Quantity"] > 0]
    if not pieces:
        return kept, unmatched

    rows, quantities, moments = zip(*pieces)
    cancelled = purchases.iloc[list(rows)].assign(
        Quantity=list(quantities), CancelledAt=pd.to_datetime(list(moments))
    )
    ledger = pd.concat([kept, cancelled]).sort_index(kind="stable").reset_index(drop=True)
    return ledger, unmatched


def build_ledger(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Turn raw rows into dated purchases that know if and when they were cancelled.

    Use `as_of` to read it. Returns the ledger and a data-quality report saying
    what was removed and why.
    """
    data = df[RAW_COLUMNS].copy()

    data["Invoice"] = data["Invoice"].astype(str)
    data["StockCode"] = data["StockCode"].astype(str)
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    for column in ("Customer ID", "Quantity", "Price"):
        data[column] = pd.to_numeric(data[column], errors="coerce")

    quality: Dict[str, float] = {"raw_rows": len(data)}

    deduplicated = drop_repeated_invoices(data)
    quality["repeated_rows_removed"] = len(data) - len(deduplicated)

    data = deduplicated.dropna(subset=["InvoiceDate", "Customer ID", "Quantity", "Price"])
    quality["incomplete_rows_removed"] = len(deduplicated) - len(data)

    data = data[data["Price"] > 0].copy()
    data["CustomerID"] = data["Customer ID"].astype(int)
    data["Description"] = data["Description"].fillna("Unknown").astype(str)
    data["Country"] = data["Country"].fillna("Unknown").astype(str)

    non_product = is_non_product(data["StockCode"])
    charges = data[non_product]
    quality["non_product_rows_removed"] = len(charges)
    quality["non_product_net_amount"] = float((charges["Quantity"] * charges["Price"]).sum())
    data = data[~non_product]

    ledger, unmatched = _match_cancellations(
        data[data["Quantity"] > 0], data[data["Quantity"] < 0]
    )
    ledger["TotalAmount"] = ledger["Quantity"] * ledger["Price"]

    cancelled = ledger["CancelledAt"].notna()
    quality["gross_revenue"] = float(ledger["TotalAmount"].sum())
    quality["cancelled_revenue"] = float(ledger.loc[cancelled, "TotalAmount"].sum())
    quality["net_revenue"] = float(ledger.loc[~cancelled, "TotalAmount"].sum())
    quality["cancelled_units_unmatched"] = float(unmatched)
    return ledger, quality


def as_of(ledger: pd.DataFrame, moment: pd.Timestamp) -> pd.DataFrame:
    """Purchases standing at `moment`, as they were known at that moment.

    A purchase cancelled later is still included, because nobody could have
    known. Netting it early would leak the future into model features. Frames
    without `CancelledAt` are only filtered by date.
    """
    visible = ledger["InvoiceDate"] <= moment
    if "CancelledAt" in ledger.columns:
        visible &= ledger["CancelledAt"].isna() | (ledger["CancelledAt"] > moment)
    return ledger[visible].drop(columns="CancelledAt", errors="ignore")


def net_transactions(ledger: pd.DataFrame) -> pd.DataFrame:
    """Purchases never cancelled within the data: the basis for reporting."""
    return ledger[ledger["CancelledAt"].isna()].drop(columns="CancelledAt")


def load_ledger(path: Path) -> pd.DataFrame:
    """Read a ledger CSV written by `run_preprocessing`."""
    return pd.read_csv(
        path,
        parse_dates=["InvoiceDate", "CancelledAt"],
        dtype={"Invoice": str, "StockCode": str},
    )


def ledger_path_for(processed_csv: Path) -> Path:
    """Where the ledger belonging to a processed CSV is stored."""
    return processed_csv.with_name(f"{processed_csv.stem}_ledger.csv")


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw rows into net product purchases.

    Removes repeated exports, incomplete rows, non-product charges and cancelled
    quantities, and adds `TotalAmount` and an integer `CustomerID`.
    """
    ledger, _ = build_ledger(df)
    return net_transactions(ledger)


def preprocessing_summary(raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> pd.DataFrame:
    """Generate a compact summary table for logging/reporting."""
    summary = {
        "raw_rows": [len(raw_df)],
        "clean_rows": [len(clean_df)],
        "rows_removed": [len(raw_df) - len(clean_df)],
        "unique_customers": [clean_df["CustomerID"].nunique()],
        "date_min": [clean_df["InvoiceDate"].min()],
        "date_max": [clean_df["InvoiceDate"].max()],
        "total_revenue": [clean_df["TotalAmount"].sum()],
    }
    return pd.DataFrame(summary)


def run_preprocessing(input_csv: Path, output_csv: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run preprocessing and save its three outputs side by side.

    - `output_csv`: net purchases, for reporting and the feature store.
    - `<output>_ledger.csv`: purchases with cancellation dates, for training.
    - `data_quality.json`: what was removed and how much it was worth.
    """
    raw_df = load_raw_data(input_csv)
    ledger, quality = build_ledger(raw_df)
    clean_df = net_transactions(ledger)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(output_csv, index=False)
    ledger.to_csv(ledger_path_for(output_csv), index=False)
    (output_csv.parent / "data_quality.json").write_text(
        json.dumps(quality, indent=2), encoding="utf-8"
    )

    return clean_df, preprocessing_summary(raw_df, clean_df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Online Retail II dataset")
    parser.add_argument(
        "--input_csv",
        type=Path,
        default=Path("project/data/online_retail_II.csv"),
        help="Path to the raw Online Retail II CSV",
    )
    parser.add_argument(
        "--output_csv",
        type=Path,
        default=Path("project/data/processed_online_retail_II.csv"),
        help="Path to save cleaned data",
    )
    args = parser.parse_args()

    _, summary_df = run_preprocessing(args.input_csv, args.output_csv)
    print("Preprocessing completed.")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
