"""Record each training run in MLflow, so runs can be compared later.

    python project/src/tracking.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db

One run per training, with a run inside it for every model that was tried. It reads the
saved training report, so logging can never change what was trained. The service still
reads `model_registry.json`: it should not need a tracking server in order to start.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.registry import ModelRegistry

EXPERIMENT = "customer-analytics"
DEFAULT_URI = "sqlite:///mlflow.db"


def log_training_run(models_dir: Path, tracking_uri: str = DEFAULT_URI) -> str:
    """Log the training saved in `models_dir`. Logging the same version again changes nothing."""
    import mlflow

    report = json.loads((models_dir / "training_report.json").read_text(encoding="utf-8"))
    record = ModelRegistry(models_dir / "model_registry.json").get("churn")
    if record is None:
        raise FileNotFoundError("No registered models. Run scripts/run_pipeline.py first.")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    earlier = mlflow.search_runs(
        experiment_names=[EXPERIMENT], output_format="list",
        filter_string=f"tags.version = '{record.version}' and tags.level = 'training'")
    if earlier:
        return earlier[0].info.run_id

    evaluation = report["evaluation"]
    shared = {
        "dataset_version": record.dataset_version,
        "horizon_days": evaluation["horizon_days"],
        "test_cutoff": evaluation["test_cutoff"],
    }
    with mlflow.start_run(run_name=record.version) as training:
        mlflow.set_tags({"version": record.version, "level": "training"})
        mlflow.log_params(shared | {
            "churn_model": report["churn"]["best_model"], "clv_model": report["clv"]["best_model"]})
        for name in ("training_report.json", "model_registry.json", "evaluation_by_cutoff.csv"):
            mlflow.log_artifact(str(models_dir / name))
        for task in ("churn", "clv"):
            for algorithm, metrics in report[task]["metrics"].items():
                with mlflow.start_run(run_name=f"{task}: {algorithm}", nested=True):
                    chosen = algorithm == report[task]["best_model"]
                    mlflow.set_tags({
                        "version": record.version, "level": "model", "task": task,
                        "chosen": str(chosen).lower()})
                    mlflow.log_params(shared | {"algorithm": algorithm})
                    mlflow.log_metrics(metrics)
        return training.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Record the latest training in MLflow")
    parser.add_argument("--models_dir", type=Path, default=PROJECT_ROOT / "models")
    parser.add_argument("--tracking_uri", default=DEFAULT_URI)
    args = parser.parse_args()
    print(f"MLflow run {log_training_run(args.models_dir, args.tracking_uri)}")


if __name__ == "__main__":
    main()
