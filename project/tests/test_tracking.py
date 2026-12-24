"""Training runs recorded in MLflow."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

mlflow = pytest.importorskip("mlflow")

from src.tracking import EXPERIMENT, log_training_run

MODELS = Path(__file__).resolve().parents[1] / "models"


def test_every_model_tried_is_recorded_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MLflow puts saved files beside the database.
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    run = log_training_run(MODELS, uri)
    assert log_training_run(MODELS, uri) == run

    report = json.loads((MODELS / "training_report.json").read_text())
    runs = mlflow.search_runs(experiment_names=[EXPERIMENT], output_format="list")
    models = [r for r in runs if r.data.tags["level"] == "model"]
    assert len(models) == sum(len(report[task]["metrics"]) for task in ("churn", "clv"))
    chosen = {r.data.tags["task"]: r for r in models if r.data.tags["chosen"] == "true"}
    for task in ("churn", "clv"):
        best = report[task]["best_model"]
        assert chosen[task].data.params["algorithm"] == best
        assert chosen[task].data.metrics == pytest.approx(report[task]["metrics"][best])
