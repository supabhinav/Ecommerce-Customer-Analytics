"""Fetch and prepare the source dataset.

The processed CSV is ~80 MB and is no longer tracked in git — committing it made
every clone and CI checkout carry it forever, for a file that is fully derivable.
This script reproduces it.

    python scripts/get_data.py                 # download raw, then preprocess
    python scripts/get_data.py --skip-download # preprocess an existing raw CSV

Inference does not need any of this: the API and dashboard read the committed
feature store (~1 MB of parquet). Data is only required to retrain or to rebuild
the feature store from scratch.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = REPO_ROOT / "project"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

RAW_CSV = PROJECT_ROOT / "data" / "online_retail_II.csv"
PROCESSED_CSV = PROJECT_ROOT / "data" / "processed_online_retail_II.csv"
UCI_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
WORKBOOK_NAME = "online_retail_II.xlsx"
WORKBOOK_SHA256 = "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980"
KAGGLE_PAGE = "https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci"


def download_raw(destination: Path) -> bool:
    """Download the public dataset from UCI and save its two sheets as one CSV."""
    if destination.exists():
        print(f"Raw dataset already present: {destination}")
        return True

    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {UCI_URL} (about 45 MB) ...")
    try:
        with urllib.request.urlopen(UCI_URL, timeout=120) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        workbook = archive.read(WORKBOOK_NAME)
    except (OSError, KeyError, zipfile.BadZipFile) as exc:
        print(
            f"Download failed: {exc}\n"
            f"  Download it manually from {KAGGLE_PAGE}\n"
            f"  and save it as {destination}"
        )
        return False

    if hashlib.sha256(workbook).hexdigest() != WORKBOOK_SHA256:
        print("The dataset at UCI has changed, so results would not be comparable. Stopping.")
        return False

    convert_workbook(io.BytesIO(workbook), destination)
    return True


def convert_workbook(workbook: io.BytesIO | Path, destination: Path) -> None:
    """Join the yearly sheets in order, keeping codes such as 00123 as text."""
    print("Converting the workbook to CSV (takes a few minutes) ...")
    sheets = pd.read_excel(
        workbook, sheet_name=None, dtype={"Invoice": str, "StockCode": str}
    )
    rows = pd.concat(sheets.values(), ignore_index=True)
    rows["Customer ID"] = rows["Customer ID"].astype("Int64")
    partial = destination.with_suffix(".partial")
    rows.to_csv(partial, index=False)
    partial.replace(destination)


def preprocess(raw_csv: Path, processed_csv: Path) -> None:
    from src.data_preprocessing import run_preprocessing

    print(f"Preprocessing {raw_csv} ...")
    _, summary = run_preprocessing(raw_csv, processed_csv)
    print(summary.to_string(index=False))
    print(f"\nWrote {processed_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and prepare the source dataset")
    parser.add_argument("--raw_csv", type=Path, default=RAW_CSV)
    parser.add_argument("--processed_csv", type=Path, default=PROCESSED_CSV)
    parser.add_argument("--skip-download", action="store_true", dest="skip_download")
    args = parser.parse_args()

    if not args.skip_download and not download_raw(args.raw_csv):
        sys.exit(1)

    if not args.raw_csv.exists():
        print(f"Raw dataset not found at {args.raw_csv}")
        sys.exit(1)

    preprocess(args.raw_csv, args.processed_csv)
    print("\nNext:")
    print("  python scripts/run_pipeline.py")


if __name__ == "__main__":
    main()
