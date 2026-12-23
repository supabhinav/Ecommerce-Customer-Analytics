"""Guards on time-ordered evaluation: no future data, no choosing on the test period."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    build_panel,
    churn_baselines,
    churn_metrics,
    clv_baselines,
    clv_metrics,
    evaluate_over_time,
    roc_auc,
    select_model,
    summarise,
    temporal_cutoffs,
    training_cutoffs,
)


def _ledger(rows):
    frame = pd.DataFrame(
        rows, columns=["CustomerID", "InvoiceDate", "TotalAmount", "CancelledAt"]
    )
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], format="ISO8601")
    frame["CancelledAt"] = pd.to_datetime(frame["CancelledAt"], format="ISO8601")
    frame["Invoice"] = [f"I{i}" for i in range(len(frame))]
    return frame.assign(StockCode="S", Quantity=1, Country="United Kingdom")


@pytest.fixture(scope="module")
def random_ledger():
    rng = np.random.default_rng(0)
    days = pd.Timestamp("2010-01-01") + pd.to_timedelta(rng.integers(0, 700, 4000), unit="D")
    return _ledger([
        (customer, day, amount, None)
        for customer, day, amount in zip(
            (rng.pareto(1.0, 4000) * 20).astype(int) % 300, days, rng.gamma(2, 50, 4000)
        )
    ])


def test_roc_auc_handles_order_and_ties():
    assert roc_auc([0, 0, 1, 1], [1, 2, 3, 4]) == 1.0
    assert roc_auc([0, 0, 1, 1], [4, 3, 2, 1]) == 0.0
    assert roc_auc([0, 1, 0, 1], [5, 5, 5, 5]) == 0.5


def test_clv_metrics_expose_underprediction():
    assert clv_metrics([100.0, 300.0], [40.0, 120.0])["PredictedOverActual"] == pytest.approx(0.4)


def test_cutoffs_are_one_horizon_apart_and_labels_are_complete():
    first, last = pd.Timestamp("2009-12-01"), pd.Timestamp("2011-12-09")
    cutoffs = temporal_cutoffs(first, last, 90)

    assert cutoffs[-1] == last - pd.Timedelta(days=90)
    assert all(b - a == pd.Timedelta(days=90) for a, b in zip(cutoffs, cutoffs[1:]))
    assert cutoffs[0] >= first + pd.Timedelta(days=180)


def test_too_little_data_is_an_error():
    with pytest.raises(ValueError, match="at least 3 cutoffs"):
        temporal_cutoffs(pd.Timestamp("2011-01-01"), pd.Timestamp("2011-12-01"), 90)


def test_panel_knows_only_what_was_known_at_the_cutoff():
    cutoff = pd.Timestamp("2011-06-01")
    ledger = _ledger([
        (1, "2011-01-01", 100.0, "2011-07-01"),  # cancelled after the cutoff
        (1, "2011-02-01", 40.0, "2011-03-01"),   # cancelled before it
        (2, "2011-01-01", 10.0, None),
        (2, "2011-06-10", 500.0, "2011-06-10 01:00"),  # bought and cancelled in the window
        (3, "2011-01-01", 10.0, None),
        (3, "2011-06-10", 70.0, None),
        (3, "2011-12-01", 999.0, None),          # beyond the window
    ])
    panel = build_panel(ledger, [cutoff], 90).set_index("CustomerID")

    assert panel["Monetary"].to_dict() == {1: 100.0, 2: 10.0, 3: 10.0}
    assert panel["FutureRevenue"].to_dict() == {1: 0.0, 2: 0.0, 3: 70.0}
    assert panel["ChurnLabel"].to_dict() == {1: 1, 2: 1, 3: 0}


def test_every_label_is_known_before_the_predicted_date(random_ledger):
    cutoffs = temporal_cutoffs(
        random_ledger["InvoiceDate"].min(), random_ledger["InvoiceDate"].max(), 90
    )
    learn_from = training_cutoffs(cutoffs, random_ledger["InvoiceDate"].min())
    assert len(learn_from) > len(cutoffs) and learn_from[-1] == cutoffs[-1]
    panel = build_panel(random_ledger, learn_from, 90)
    seen = []

    def spy(train, rows):
        assert "ChurnLabel" not in rows and "FutureRevenue" not in rows
        seen.append((train["Cutoff"].max() + pd.Timedelta(days=90), rows["Cutoff"].iloc[0]))
        return np.zeros(len(rows))

    results = evaluate_over_time(panel, {"spy": spy}, "ChurnLabel", churn_metrics, cutoffs, 90)

    assert all(label_known <= predicted for label_known, predicted in seen)
    assert results["Split"].tolist() == ["validation"] * (len(cutoffs) - 2) + ["test"]


def test_selection_ignores_the_test_period():
    results = pd.DataFrame({
        "Model": ["steady", "lucky"] * 2,
        "Cutoff": [1, 1, 2, 2],
        "Split": ["validation"] * 2 + ["test"] * 2,
        "TrainRows": 1,
        "ROC_AUC": [0.8, 0.6, 0.7, 0.99],
    })
    summary = summarise(results)

    assert select_model(summary, ["steady", "lucky"], "ROC_AUC") == "steady"
    assert summary["steady"]["ROC_AUC"] == 0.7
    assert summary["steady"]["Val_ROC_AUC"] == 0.8


def test_baselines_run_on_a_panel_and_find_signal(random_ledger):
    cutoffs = temporal_cutoffs(
        random_ledger["InvoiceDate"].min(), random_ledger["InvoiceDate"].max(), 90
    )
    panel = build_panel(random_ledger, cutoffs, 90)
    churn = summarise(evaluate_over_time(
        panel, churn_baselines(), "ChurnLabel", churn_metrics, cutoffs, 90
    ))
    clv = summarise(evaluate_over_time(
        panel, clv_baselines(90), "FutureRevenue", clv_metrics, cutoffs, 90
    ))

    assert all(m["ROC_AUC"] > 0.6 for m in churn.values())
    assert all(m["SpearmanR"] > 0.3 for m in clv.values())
    assert "BrierScore" not in churn["Baseline_Recency"], "recency is not a probability"
