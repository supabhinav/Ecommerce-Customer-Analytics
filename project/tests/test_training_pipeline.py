"""The whole offline pipeline on a small synthetic dataset, then the service on top."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from src import train_models
from src.baselines import BgNbdChurnModel
from src.feature_store import FeatureStore
from src.registry import ModelRegistry
from src.services.prediction_service import PredictionService

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.append(str(SCRIPTS))

import run_pipeline


def _raw_dataset(seed: int = 0) -> pd.DataFrame:
    """Two years of orders from customers with different buying rates."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2009-12-01")
    rows = []
    for customer in range(1, 181):
        gap = rng.uniform(15, 150)
        stops = rng.uniform(100, 1200)
        day = rng.uniform(0, 400)
        while day < min(738, stops + 100):
            invoice = str(500000 + len(rows))
            when = start + pd.Timedelta(days=float(day)).floor("min")
            for _ in range(rng.integers(1, 4)):
                rows.append({
                    "Invoice": invoice, "StockCode": str(20000 + rng.integers(0, 40)),
                    "Description": "Item", "Quantity": int(rng.integers(1, 12)),
                    "InvoiceDate": when, "Price": round(float(rng.uniform(1, 20)), 2),
                    "Customer ID": float(customer),
                    "Country": "France" if customer % 7 == 0 else "United Kingdom",
                })
            day += rng.exponential(gap)
    returned = [
        {**row, "Invoice": f"C{row['Invoice']}", "Quantity": -row["Quantity"],
         "InvoiceDate": row["InvoiceDate"] + pd.Timedelta(days=2)}
        for row in rows[::25]
    ]
    return pd.DataFrame(rows + returned)


def _kind(name: str) -> str:
    if not name.startswith("BGNBD"):
        return "ml"
    return "blend" if name.endswith("blend") else "bgnbd"


@pytest.fixture(scope="module", params=["ml", "bgnbd", "blend"])
def pipeline(request, tmp_path_factory):
    """Run once for each kind of winner."""
    root = tmp_path_factory.mktemp("pipeline")
    raw = root / "raw.csv"
    _raw_dataset().to_csv(raw, index=False)

    # Light models: this checks the wiring, not model quality.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(train_models, "_clv_candidates", lambda: {"Linear": LinearRegression()})
        patch.setattr(train_models, "_churn_candidates", lambda: {
            "Logistic": LogisticRegression(max_iter=300),
            "LogisticStrong": LogisticRegression(max_iter=300, C=0.001),
        })
        choose = train_models.select_model
        patch.setattr(train_models, "select_model", lambda summary, names, metric: choose(
            summary, [n for n in names if _kind(n) == request.param] or names, metric,
        ))
        report = run_pipeline.run(raw, root / "processed.csv", root / "models", root / "store")
    return root, report


def test_report_separates_validation_from_the_final_test(pipeline):
    _, report = pipeline
    evaluation = report["evaluation"]
    assert evaluation["test_cutoff"] not in evaluation["validation_cutoffs"]

    churn = report["churn"]["metrics"]
    assert {"Baseline_Recency", "BGNBD", "Logistic"} <= set(churn)
    assert not report["churn"]["best_model"].startswith("Baseline")


def test_explanations_and_what_if_work_for_either_winner(pipeline):
    root, _ = pipeline
    store = FeatureStore(root / "store" / "features.parquet")
    service = PredictionService(store, root / "models")
    frame = store.frame()
    # A recent repeat buyer, so there is room for the churn risk to rise.
    repeat_buyers = frame[frame["Frequency"] >= 3]
    customer = int(repeat_buyers.sort_values("Recency")["CustomerID"].iloc[0])

    explained = service.predict(customer)
    for task in ("CLV", "Churn"):
        assert sum(abs(f["Contribution"]) for f in explained.shap_top_features[task]) > 0

    recency = float(store.get_customer(customer)["Recency"])
    before, after = service.simulate(customer, {"Recency": recency + 300})
    assert after.churn_probability > before.churn_probability


def test_dashboard_scores_match_the_service_for_every_customer(pipeline):
    """The executive totals and the customer pages must describe the same day."""
    root, _ = pipeline
    batch = pd.read_csv(root / "models" / "customer_predictions.csv")
    store = FeatureStore(root / "store" / "features.parquet")
    service = PredictionService(
        store, root / "models", ModelRegistry(root / "models" / "model_registry.json")
    )

    assert set(batch["CustomerID"]) == set(store.customer_ids())
    for row in batch.head(25).itertuples():
        live = service.predict(row.CustomerID, include_explanations=False)
        assert live.churn_probability == pytest.approx(row.ChurnProbability, abs=1e-6)
        assert live.predicted_clv == pytest.approx(row.PredictedCLV, rel=1e-6, abs=1e-6)
        assert live.cluster_label == row.ClusterLabel
        assert "; ".join(live.recommendation_actions) == row.RecommendedActions


def test_registry_describes_the_trained_models(pipeline):
    root, report = pipeline
    record = ModelRegistry(root / "models" / "model_registry.json").get("churn")

    assert record.algorithm == report["churn"]["best_model"]
    timing, behaviour = BgNbdChurnModel.feature_columns, train_models.CHURN_FEATURES
    expected = {"BGNBD": timing, "BGNBD_Logistic_blend": timing + behaviour}
    assert record.feature_list == expected.get(record.algorithm, behaviour)
    assert "Val_ROC_AUC" in record.metrics


def test_training_without_a_ledger_explains_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="data_preprocessing.py"):
        train_models.train_all_models(tmp_path / "missing.csv", tmp_path, 90)
