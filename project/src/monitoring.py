"""Is the churn model still working, and when should it be retrained?

    python project/src/monitoring.py

Replays history. A model is trained once and then left alone, as if deployed. Every
30 days it is checked in two ways:

- Drift: have the customers, or the scores, changed since training? Known at once.
- Accuracy: did the predicted customers really leave? Known 90 days later.

A second model, retrained before every check, shows what retraining would have gained.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.evaluation import build_panel, churn_metrics, temporal_cutoffs, training_cutoffs
from src.feature_engineering import build_clv_dataset

REPORT_NAME = "monitoring.json"
CHECK_EVERY_DAYS = 30

# Common rules of thumb for the population stability index.
PSI_WATCH, PSI_ACT = 0.10, 0.25
# Accuracy may fall this far below its first measurement before someone must act.
AUC_WATCH, AUC_ACT = 0.02, 0.04
# Predicted churners divided by actual ones. 1.0 is exact.
RATIO_WATCH, RATIO_ACT = 0.15, 0.30


def population_stability(reference, current, bins: int = 10) -> float:
    """How far a distribution has moved: 0 is identical, above 0.25 is a large change.

    Bins hold equal shares of the reference, so a long tail cannot dominate.
    """
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))

    def shares(values: np.ndarray) -> np.ndarray:
        counts = np.bincount(np.searchsorted(edges, values, side="left"), minlength=len(edges) + 1)
        return np.clip(counts / len(values), 1e-4, None)

    before, after = shares(reference), shares(current)
    return float(np.sum((after - before) * np.log(after / before)))


def _level(value: float, watch: float, act: float) -> str:
    return "act" if value > act else "watch" if value > watch else "ok"


def _worst(levels: list[str]) -> str:
    return max(levels, key=["ok", "watch", "act"].index)


def _customers(ledger: pd.DataFrame, moment: pd.Timestamp, horizon_days: int) -> pd.DataFrame:
    """Every customer as they looked on that date."""
    return build_clv_dataset(ledger, horizon_days=horizon_days, cutoff_date=moment).drop(
        columns=["FutureRevenue"])


def monitor_churn(ledger: pd.DataFrame, features: list[str], horizon_days: int = 90) -> dict:
    """Replay the checks a deployed churn model would have had."""
    # Imported here because pages that only read the report need no modelling libraries.
    from src.churn_blend import BgNbdLogisticBlend

    first, last = ledger["InvoiceDate"].min(), ledger["InvoiceDate"].max()
    cutoffs = temporal_cutoffs(first, last, horizon_days)
    deployed = cutoffs[1]
    horizon = pd.Timedelta(days=horizon_days)
    panel = build_panel(ledger, training_cutoffs(cutoffs, first), horizon_days)

    def train(moment: pd.Timestamp, customers: pd.DataFrame) -> "BgNbdLogisticBlend":
        # Only outcomes already known on that date.
        past = panel[panel["Cutoff"] <= moment - horizon]
        return BgNbdLogisticBlend(horizon_days, features).fit_over_time(
            past, past["ChurnLabel"], customers)

    at_deployment = _customers(ledger, deployed, horizon_days)
    frozen = train(deployed, at_deployment)
    reference_scores = frozen.output(at_deployment)

    checks: list[dict] = []
    first_auc: float | None = None
    # Counted back from the newest data, so the latest check uses all of it.
    count = (last - deployed).days // CHECK_EVERY_DAYS
    for back in range(count, -1, -1):
        moment = last - pd.Timedelta(days=CHECK_EVERY_DAYS * back)
        customers = _customers(ledger, moment, horizon_days)
        scores = frozen.output(customers)
        drift = {
            name: round(population_stability(at_deployment[name], customers[name]), 4)
            for name in features
        }
        score_drift = population_stability(reference_scores, scores)
        levels = [_level(score_drift, PSI_WATCH, PSI_ACT)]
        check = {
            "date": str(moment.date()),
            "customers": len(customers),
            "score_drift": round(score_drift, 4),
            "feature_drift": drift,
            "predicted_churn": round(float(scores.mean()), 4),
        }
        if moment + horizon <= last:
            outcome = build_clv_dataset(ledger, horizon_days=horizon_days, cutoff_date=moment)
            left = (outcome["FutureRevenue"] <= 0).astype(int)
            kept, fresh = (
                churn_metrics(left, model.output(outcome))
                for model in (frozen, train(moment, customers))
            )
            first_auc = first_auc or kept["ROC_AUC"]
            levels += [
                _level(first_auc - kept["ROC_AUC"], AUC_WATCH, AUC_ACT),
                _level(abs(kept["PredictedOverActual"] - 1.0), RATIO_WATCH, RATIO_ACT),
            ]
            check |= {
                "actual_churn": round(float(left.mean()), 4),
                "auc": round(kept["ROC_AUC"], 4),
                "auc_if_retrained": round(fresh["ROC_AUC"], 4),
                "predicted_over_actual": round(kept["PredictedOverActual"], 4),
                "predicted_over_actual_if_retrained": round(fresh["PredictedOverActual"], 4),
            }
        check["status"] = _worst(levels)
        checks.append(check)

    return {
        "deployed": str(deployed.date()),
        "horizon_days": horizon_days,
        "thresholds": {
            "drift": [PSI_WATCH, PSI_ACT],
            "auc_fall": [AUC_WATCH, AUC_ACT],
            "churn_error": [RATIO_WATCH, RATIO_ACT],
        },
        "checks": checks,
    }


def write_report(processed_csv: Path, directory: Path, horizon_days: int = 90) -> dict:
    """Build the report the API and the dashboard read."""
    from src.data_preprocessing import ledger_path_for, load_ledger
    from src.train_models import CHURN_FEATURES

    report = monitor_churn(load_ledger(ledger_path_for(processed_csv)), CHURN_FEATURES, horizon_days)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / REPORT_NAME).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def read_report(directory: Path) -> dict:
    path = directory / REPORT_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run project/src/monitoring.py to build it.")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    from src.config import get_settings

    settings = get_settings()
    parser = argparse.ArgumentParser(description="Check the churn model against later data")
    parser.add_argument("--data_path", type=Path, default=settings.data_path)
    parser.add_argument("--output", type=Path, default=settings.analytics_store_path)
    args = parser.parse_args()
    for check in write_report(args.data_path, args.output)["checks"]:
        print(f"{check['date']}  {check['status']:5}  score drift {check['score_drift']:.3f}  "
              f"AUC {check.get('auc', 'not known yet')}")


if __name__ == "__main__":
    main()
