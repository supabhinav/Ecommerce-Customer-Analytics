"""Evaluation that follows time.

A random split asks "can the model fill in customers it did not see, on a date
it did see?". In use, the question is "can it predict the next 90 days?". Here
every model is trained on earlier cutoffs and scored on a later one:

    cutoffs      c1   c2   c3   c4   c5
    fold 1       fit  validate
    fold 2       fit  fit  validate
    fold 3       fit  fit  fit  validate
    final test   fit  fit  fit  fit  test

Training also uses dates in between, one every 30 days, for more examples.

Models are chosen on the mean validation score. The final cutoff never takes
part in that choice. A training date is only used once its label is complete, that
is, at least one horizon before the date being predicted.
"""

from __future__ import annotations

from typing import Callable, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from src.feature_engineering import build_clv_dataset

# Takes training rows and the rows to score; returns one score per scored row.
FitPredict = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]
Metrics = Dict[str, float]


# --- metrics ----------------------------------------------------------------


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, float) - np.asarray(y_pred, float)) ** 2)))


def spearman(y_true, y_pred) -> float:
    """Rank correlation: does the model order customers correctly?

    Revenue is dominated by a few very large customers, so squared error mostly
    measures how those few were fitted. Targeting uses the order.
    """
    return float(spearmanr(y_true, y_pred).statistic)


def top_decile_lift(y_true, y_pred, decile: float = 0.1) -> float:
    """Mean actual revenue of the top-scored decile over the overall mean."""
    y_true = np.asarray(y_true, dtype=float)
    overall_mean = y_true.mean()
    if overall_mean <= 0:
        return float("nan")
    cutoff = max(1, int(len(y_true) * decile))
    top = np.argsort(np.asarray(y_pred))[::-1][:cutoff]
    return float(y_true[top].mean() / overall_mean)


def roc_auc(y_true, y_score) -> float:
    """Chance that a random positive outranks a random negative; ties count half."""
    positive = np.asarray(y_true).astype(bool)
    n_positive, n_negative = positive.sum(), (~positive).sum()
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    rank_sum = rankdata(y_score)[positive].sum()
    return float((rank_sum - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


def churn_metrics(y_true, y_score) -> Metrics:
    """`BrierScore` and `PredictedOverActual` only mean something for probabilities."""
    y_true, y_score = np.asarray(y_true, float), np.asarray(y_score, float)
    metrics = {"ROC_AUC": roc_auc(y_true, y_score)}
    if y_score.min() >= 0.0 and y_score.max() <= 1.0:
        metrics["BrierScore"] = float(np.mean((y_true - y_score) ** 2))
        metrics["PredictedOverActual"] = _ratio_of_means(y_true, y_score)
    return metrics


def clv_metrics(y_true, y_pred) -> Metrics:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    total = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "SpearmanR": spearman(y_true, y_pred),
        "TopDecileLift": top_decile_lift(y_true, y_pred),
        "MAE": float(np.mean(np.abs(y_true - y_pred))),
        "RMSE": rmse(y_true, y_pred),
        "R2": 1.0 - float(np.sum((y_true - y_pred) ** 2)) / total if total > 0 else float("nan"),
        # 1.0 is unbiased. Below 1.0, the model promises less than arrives.
        "PredictedOverActual": _ratio_of_means(y_true, y_pred),
    }


def _ratio_of_means(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(y_pred.mean() / y_true.mean()) if y_true.mean() > 0 else float("nan")


# --- data -------------------------------------------------------------------


def temporal_cutoffs(
    first: pd.Timestamp, last: pd.Timestamp, horizon_days: int, min_history_days: int = 180
) -> List[pd.Timestamp]:
    """Cutoffs one horizon apart, oldest first; the newest has a full label window."""
    step = pd.Timedelta(days=horizon_days)
    earliest = first + pd.Timedelta(days=min_history_days)
    cutoffs = []
    cutoff = last - step
    while cutoff >= earliest:
        cutoffs.append(cutoff)
        cutoff -= step
    if len(cutoffs) < 3:
        raise ValueError(
            f"Need at least 3 cutoffs to train, validate and test; {first:%Y-%m-%d} to "
            f"{last:%Y-%m-%d} gives {len(cutoffs)} at a {horizon_days}-day horizon."
        )
    return cutoffs[::-1]


def training_cutoffs(
    scored: List[pd.Timestamp], first: pd.Timestamp, step_days: int = 30,
    min_history_days: int = 180,
) -> List[pd.Timestamp]:
    """Dates to learn from: every `step_days` back from the newest scored cutoff."""
    earliest = first + pd.Timedelta(days=min_history_days)
    dates = set(scored)
    date = scored[-1]
    while date >= earliest:
        dates.add(date)
        date -= pd.Timedelta(days=step_days)
    return sorted(dates)


def build_panel(
    ledger: pd.DataFrame, cutoffs: List[pd.Timestamp], horizon_days: int
) -> pd.DataFrame:
    """One row per customer per cutoff: what was known then, and what came next."""
    frames = []
    for cutoff in cutoffs:
        rows = build_clv_dataset(ledger, horizon_days=horizon_days, cutoff_date=cutoff)
        frames.append(rows.assign(Cutoff=cutoff))
    panel = pd.concat(frames, ignore_index=True)
    panel["ChurnLabel"] = (panel["FutureRevenue"] <= 0).astype(int)
    return panel


# --- evaluation -------------------------------------------------------------


def evaluate_over_time(
    panel: pd.DataFrame,
    models: Dict[str, FitPredict],
    target: str,
    score: Callable[[pd.Series, np.ndarray], Metrics],
    cutoffs: List[pd.Timestamp],
    horizon_days: int,
) -> pd.DataFrame:
    """Score every model at each of `cutoffs` after the first.

    Returns one row per model and cutoff. `Split` is "test" for the final
    cutoff and "validation" for the others.
    """
    horizon = pd.Timedelta(days=horizon_days)
    rows = []
    for cutoff in cutoffs[1:]:
        train = panel[panel["Cutoff"] <= cutoff - horizon]
        held_out = panel[panel["Cutoff"] == cutoff]
        split = "test" if cutoff == cutoffs[-1] else "validation"
        for name, fit_predict in models.items():
            # The target is withheld, so no model can read the answer.
            predictions = fit_predict(
                train, held_out.drop(columns=["FutureRevenue", "ChurnLabel"])
            )
            rows.append({
                "Model": name,
                "Cutoff": cutoff,
                "Split": split,
                "TrainRows": len(train),
                **score(held_out[target], np.asarray(predictions, dtype=float)),
            })
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> Dict[str, Metrics]:
    """Per model: final-test metrics under their own names, validation as `Val_*`."""
    metric_names = [
        c for c in results.columns if c not in ("Model", "Cutoff", "Split", "TrainRows")
    ]
    summary: Dict[str, Metrics] = {}
    for model, rows in results.groupby("Model", sort=False):
        validation = rows.loc[rows["Split"] == "validation", metric_names]
        test = rows.loc[rows["Split"] == "test", metric_names].iloc[0]
        summary[str(model)] = {
            **{name: float(value) for name, value in test.items() if pd.notna(value)},
            **{f"Val_{n}": float(v) for n, v in validation.mean().items() if pd.notna(v)},
        }
        if len(validation) > 1:
            summary[str(model)].update({
                f"Val_{n}_std": float(v) for n, v in validation.std().items() if pd.notna(v)
            })
    return summary


def select_model(summary: Dict[str, Metrics], candidates: List[str], metric: str) -> str:
    """Best candidate by mean validation score. Never looks at the test cutoff."""
    return max(candidates, key=lambda name: summary[name][f"Val_{metric}"])


def churn_baselines() -> Dict[str, FitPredict]:
    """Reference only: recency ranks customers but is not a probability."""
    return {"Baseline_Recency": lambda train, rows: rows["Recency"].to_numpy()}


def clv_baselines(horizon_days: int) -> Dict[str, FitPredict]:
    """Reference only: the customer carries on spending at their past rate."""
    return {
        "Baseline_SpendRate": lambda train, rows: (
            rows["Monetary"] / rows["Tenure"].clip(lower=horizon_days) * horizon_days
        ).to_numpy(),
    }
