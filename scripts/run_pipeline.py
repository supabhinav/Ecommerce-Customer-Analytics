"""Reproduce every published number and artifact from the raw dataset.

    python scripts/run_pipeline.py                 # raw CSV already in project/data
    python scripts/run_pipeline.py --download      # fetch it from UCI first

Runs preprocessing, training with time-ordered evaluation, scoring of all current
customers, the feature store, the dashboard aggregates, the model registry and the
monitoring report. The run is recorded in MLflow when it is installed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for location in (REPO_ROOT / "project", REPO_ROOT / "scripts"):
    if str(location) not in sys.path:
        sys.path.append(str(location))

from get_data import PROCESSED_CSV, RAW_CSV, download_raw


def run(
    raw_csv: Path, processed_csv: Path, models_dir: Path, store_dir: Path, horizon_days: int = 90,
    track: bool = False,
) -> dict:
    """Run every step in order and return the training report."""
    from src.analytics_store import build_analytics_store
    from src.build_feature_store import register_models
    from src.data_preprocessing import run_preprocessing
    from src.feature_store import build_feature_store
    from src.monitoring import write_report
    from src.tracking import log_training_run
    from src.train_models import train_all_models

    print("1/5 Preprocessing")
    run_preprocessing(raw_csv, processed_csv)
    print((processed_csv.parent / "data_quality.json").read_text(encoding="utf-8"))

    print("2/5 Training, evaluating and scoring")
    report = train_all_models(processed_csv, models_dir, horizon_days)

    print("3/5 Building the feature store and dashboard aggregates")
    build_feature_store(processed_csv, store_dir / "features.parquet")
    build_analytics_store(processed_csv, store_dir)

    print("4/5 Registering models")
    register_models(models_dir, models_dir / "model_registry.json", processed_csv)

    print("5/5 Checking the churn model against later data")
    write_report(processed_csv, store_dir, horizon_days)
    if track and importlib.util.find_spec("mlflow"):
        print(f"Recorded in MLflow as run {log_training_run(models_dir)}")
    return report


def format_results(report: dict) -> str:
    evaluation = report["evaluation"]
    lines = [f"Final test cutoff {evaluation['test_cutoff']}, {evaluation['horizon_days']} days ahead"]
    for task, metric in (("churn", "ROC_AUC"), ("clv", "SpearmanR")):
        lines.append(f"\n{task} ({metric}: validation mean / final test)")
        for name, metrics in report[task]["metrics"].items():
            chosen = "  <- chosen" if name == report[task]["best_model"] else ""
            lines.append(
                f"  {name:28} {metrics[f'Val_{metric}']:.3f} / {metrics[metric]:.3f}{chosen}"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild all artifacts from raw data")
    parser.add_argument("--raw_csv", type=Path, default=RAW_CSV)
    parser.add_argument("--horizon_days", type=int, default=90)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    if args.download and not download_raw(args.raw_csv):
        sys.exit(1)
    if not args.raw_csv.exists():
        sys.exit(f"Raw dataset not found at {args.raw_csv}. Use --download, or see get_data.py.")

    project = REPO_ROOT / "project"
    report = run(
        args.raw_csv, PROCESSED_CSV, project / "models", project / "feature_store",
        args.horizon_days, track=True,
    )
    print(json.dumps(report["evaluation"], indent=2))
    results = format_results(report)
    print(f"\n{results}")
    if os.environ.get("GITHUB_ACTIONS"):
        # Shows the scores on the run page, not only inside the log.
        print("::notice title=Training results::" + results.replace("\n", "%0A"))


if __name__ == "__main__":
    main()
