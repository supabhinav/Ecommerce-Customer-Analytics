"""Drift measure, the replayed checks and the Model Health page."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.monitoring import monitor_churn, population_stability, read_report

PROJECT = Path(__file__).resolve().parents[1]


def test_drift_is_zero_for_the_same_data_and_grows_with_the_change():
    before = np.random.default_rng(0).lognormal(size=5_000)
    assert population_stability(before, before) == 0
    small, large = (population_stability(before, before * factor) for factor in (1.1, 3.0))
    assert 0 < small < 0.1 < 0.25 < large


def test_drift_matches_a_hand_calculation():
    # Half zeros becomes a quarter zeros: (.25-.5)ln(.25/.5) + (.75-.5)ln(.75/.5)
    before, after = [0, 0, 1, 1], [0, 1, 1, 1]
    expected = -0.25 * np.log(0.5) + 0.25 * np.log(1.5)
    assert population_stability(before, after) == pytest.approx(expected)


def _ledger(leave_after: str | None = None) -> pd.DataFrame:
    """Customers who order at their own pace; some stop for good."""
    random = np.random.default_rng(1)
    rows = []
    for customer in range(1, 241):
        moment = pd.Timestamp("2010-01-01") + pd.Timedelta(days=int(random.integers(0, 330)))
        pace, stays = random.uniform(10, 60), random.uniform(0.75, 0.98)
        while moment < pd.Timestamp("2011-06-30"):
            rows.append({"Invoice": f"{customer}-{len(rows)}", "InvoiceDate": moment,
                         "CustomerID": customer, "TotalAmount": float(random.uniform(5, 50)),
                         "Quantity": 1, "Country": "United Kingdom", "StockCode": "A",
                         "CancelledAt": pd.NaT})
            if random.random() > stays:
                break
            moment += pd.Timedelta(days=1 + random.exponential(pace))
    # A fixed last order keeps the check dates the same whoever leaves.
    rows.append(rows[-1] | {"Invoice": "end", "CustomerID": 3,
                            "InvoiceDate": pd.Timestamp("2011-06-30")})
    ledger = pd.DataFrame(rows).sort_values("InvoiceDate", ignore_index=True)
    if leave_after:
        gone = (ledger["InvoiceDate"] > leave_after) & (ledger["CustomerID"] % 3 != 0)
        ledger = ledger[~gone].reset_index(drop=True)
    return ledger


FEATURES = ["Recency", "Frequency", "Monetary", "Tenure"]


def test_a_change_after_a_check_cannot_alter_it():
    """The checks must only use what was known at the time."""
    steady, changed = (monitor_churn(_ledger(leave), FEATURES) for leave in (None, "2011-02-15"))
    known = ["date", "customers", "score_drift", "feature_drift", "predicted_churn"]
    early = [c for c in steady["checks"] if c["date"] <= "2011-02-15"]
    assert len(early) >= 2
    for before, after in zip(early, changed["checks"]):
        assert {k: before[k] for k in known} == {k: after[k] for k in known}


def test_customers_leaving_suddenly_raises_the_alarm():
    checks = monitor_churn(_ledger("2011-02-15"), FEATURES)["checks"]
    assert any(check["status"] == "act" for check in checks)
    # Outcomes of the last 90 days are not known yet, but drift is.
    assert "auc" not in checks[-1] and checks[-1]["score_drift"] >= 0


# --- what is published ------------------------------------------------------


def test_published_report_agrees_with_the_training_report():
    """Both score a freshly trained model on the final test date."""
    import json

    report = read_report(PROJECT / "feature_store")
    training = json.loads((PROJECT / "models" / "training_report.json").read_text())
    check = next(c for c in report["checks"] if c["date"] == training["evaluation"]["test_cutoff"])
    expected = training["churn"]["metrics"]["BGNBD_Logistic_blend"]["ROC_AUC"]
    assert check["auc_if_retrained"] == pytest.approx(expected, abs=2e-3)


def _page(directory: Path) -> AppTest:
    return AppTest.from_string(f"""
import sys
sys.path.insert(0, {str(PROJECT)!r})
from pathlib import Path
from app.monitoring_page import monitoring_page
monitoring_page(Path({str(directory)!r}))
""", default_timeout=60).run()


def test_page_shows_the_checks():
    page = _page(PROJECT / "feature_store")
    assert not page.exception and not page.error
    assert [m.label for m in page.metric] == [
        "Ranking skill (AUC)", "If retrained", "Predicted / actual churn", "Checks needing action"]
    assert len(page.dataframe[0].value) == len(read_report(PROJECT / "feature_store")["checks"])


def test_page_says_what_to_run_when_there_is_no_report(tmp_path):
    assert "monitoring.py" in _page(tmp_path).error[0].value
