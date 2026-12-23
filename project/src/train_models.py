"""Training orchestration for clustering, CLV regression, and churn classification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, Tuple
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.baselines import BgNbdChurnModel, BgNbdClvModel
from src.churn_blend import BgNbdLogisticBlend
from src.data_preprocessing import ledger_path_for, load_ledger, net_transactions
from src.evaluation import (
    build_panel,
    churn_baselines,
    churn_metrics,
    clv_baselines,
    clv_metrics,
    evaluate_over_time,
    select_model,
    summarise,
    temporal_cutoffs,
    training_cutoffs,
)
from src.evaluation import rmse as _rmse
from src.evaluation import spearman as _spearman
from src.evaluation import top_decile_lift as _top_decile_lift
from src.feature_engineering import (
    BEHAVIOUR_COLUMNS,
    build_customer_aggregates,
    make_recommendation_actions,
    run_rfm_clustering,
)
from src.explainability import (
    explain_churn_prediction,
    explain_clv_prediction,
    save_feature_importance_plot,
)

try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception:  # pragma: no cover
    XGBClassifier = None
    XGBRegressor = None


RANDOM_STATE = 42

# Forest artifacts are ~70 MB uncompressed and live in git. compress=3 cuts that
# ~4x for a negligible load-time cost, and the models are byte-identical on load.
ARTIFACT_COMPRESSION = 3

# Declared once so the trainers, the saved artifacts and inference cannot drift.
CLV_NUMERIC_FEATURES = [
    "Recency",
    "Frequency",
    "Monetary",
    "AverageBasketSize",
    "PurchaseFrequency",
    "Tenure",
    "AvgInterPurchaseDays",
    "DistinctProducts",
    "AvgItemsPerInvoice",
    "RecentRevenueShare",
]
CLV_CATEGORICAL_FEATURES = ["Country"]
CLV_FEATURES = CLV_NUMERIC_FEATURES + CLV_CATEGORICAL_FEATURES

# Behaviour only. PredictedCLV and ClusterLabel used to be inputs, but both come
# from models fitted on other data at scoring time than at training time, so
# their meaning shifted between the two.
CHURN_FEATURES = CLV_NUMERIC_FEATURES + BEHAVIOUR_COLUMNS


def _save_json(payload: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def _out_of_fold_predictions(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    clip_negative: bool = False,
) -> np.ndarray:
    """Predict every row using a model fitted without that row.

    The churn model consumes PredictedCLV as a feature, and the CLV model is
    trained against revenue in the same window the churn label comes from
    (`FutureRevenue > 0` is exactly `ChurnLabel == 0`). Scoring the CLV training
    rows in-sample therefore leaks the churn label through a memorised
    prediction. Out-of-fold scoring keeps the feature usable without it.
    """
    predictions = cross_val_predict(
        pipeline,
        X,
        y,
        cv=KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=1,
    )
    if clip_negative:
        predictions = np.clip(predictions, 0.0, None)
    return predictions


class TwoStageCLVRegressor(BaseEstimator, RegressorMixin):
    """Zero-inflated CLV model: E[revenue] = P(purchase) x E[spend | purchase].

    Roughly 57% of customers generate no revenue in the forecast window, so a
    single regressor spends most of its capacity predicting zeros and fits the
    spending customers poorly. Splitting the problem lets each stage solve a
    well-posed task: a classifier estimates purchase probability, and a
    regressor fit only on purchasers estimates spend in log space, where the
    heavy revenue tail no longer dominates squared error.
    """

    def __init__(self, classifier=None, regressor=None):
        self.classifier = classifier
        self.regressor = regressor

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        purchased = (y > 0).astype(int)

        self.classifier_ = clone(self.classifier)
        self.classifier_.fit(X, purchased)

        self.regressor_ = clone(self.regressor)
        buyers = purchased == 1
        self.regressor_.fit(X[buyers], np.log1p(y[buyers]))

        return self

    def predict(self, X):
        purchase_prob = self.classifier_.predict_proba(X)[:, 1]
        expected_spend = np.expm1(self.regressor_.predict(X))
        return purchase_prob * np.clip(expected_spend, 0.0, None)


def _clv_preprocessor() -> ColumnTransformer:
    """Build the shared CLV feature transformer (dense output for SHAP)."""
    numeric_features = CLV_NUMERIC_FEATURES
    categorical_features = CLV_CATEGORICAL_FEATURES

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numeric_features,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                categorical_features,
            ),
        ]
    )


def _clv_candidates() -> Dict[str, object]:
    """Unfitted CLV estimators to compare."""

    def _log_target(estimator: object) -> TransformedTargetRegressor:
        """Fit the estimator on log1p(revenue) and invert predictions to currency."""
        return TransformedTargetRegressor(
            regressor=estimator, func=np.log1p, inverse_func=np.expm1
        )

    # Kept deliberately: the raw-target model the first version shipped.
    candidates: Dict[str, object] = {
        "LinearRegression_raw": LinearRegression(),
        "RandomForestRegressor_log": _log_target(
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=3,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
        ),
    }

    if XGBRegressor is not None:
        xgb_reg_params = dict(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        candidates["XGBoostRegressor_log"] = _log_target(XGBRegressor(**xgb_reg_params))
        candidates["TwoStageXGBoost"] = TwoStageCLVRegressor(
            classifier=XGBClassifier(
                n_estimators=400,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            regressor=XGBRegressor(**xgb_reg_params),
        )

    return candidates


def _train_clv_model(clv_df: pd.DataFrame) -> Tuple[Pipeline, Dict[str, Dict[str, float]], str, pd.DataFrame]:
    """Compare CLV candidates on one random split. Used by the notebooks only.

    `train_all_models` uses time-ordered evaluation instead; quote those figures.

    All metrics are reported on the original currency scale, so log-target and
    two-stage models stay directly comparable to the raw-target baseline.
    """
    feature_cols = CLV_FEATURES
    target_col = "FutureRevenue"

    X = clv_df[feature_cols].copy()
    y = clv_df[target_col].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    candidates = _clv_candidates()

    metrics: Dict[str, Dict[str, float]] = {}
    fitted_models: Dict[str, Pipeline] = {}
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for model_name, estimator in candidates.items():
        pipe = Pipeline([
            ("preprocessor", _clv_preprocessor()),
            ("model", estimator),
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        # 5-fold CV on the training split guards against a lucky holdout.
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=1)

        metrics[model_name] = {
            "RMSE": _rmse(y_test, pred),
            "R2": float(r2_score(y_test, pred)),
            "MAE": float(mean_absolute_error(y_test, pred)),
            "SpearmanR": _spearman(y_test, pred),
            "TopDecileLift": _top_decile_lift(y_test, pred),
            "CV_R2_mean": float(np.mean(cv_r2)),
            "CV_R2_std": float(np.std(cv_r2)),
        }
        fitted_models[model_name] = pipe

    # Selected on rank correlation, not RMSE: a single customer contributes ~80%
    # of the holdout sum of squares, so RMSE ranks models mostly by how they
    # happened to fit that one point. Spearman reflects the targeting quality
    # the dashboard and recommendation rules actually depend on.
    best_name = max(metrics, key=lambda name: metrics[name]["SpearmanR"])
    best_model = fitted_models[best_name]

    return best_model, metrics, best_name, X


def _churn_preprocessor() -> ColumnTransformer:
    """Impute and scale the numeric churn features."""
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                CHURN_FEATURES,
            ),
        ]
    )


def _churn_candidates() -> Dict[str, object]:
    """Unfitted churn estimators to compare."""
    candidates: Dict[str, object] = {
        "LogisticRegression": LogisticRegression(max_iter=300),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=400,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }
    if XGBClassifier is not None:
        candidates["XGBoostClassifier"] = XGBClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    return candidates


def _train_churn_model(churn_df: pd.DataFrame) -> Tuple[Pipeline, Dict[str, Dict[str, float]], str, pd.DataFrame]:
    """Compare churn candidates on one random split. Used by the notebooks only.

    `train_all_models` uses time-ordered evaluation instead; quote those figures.

    Recency is a legitimate feature here: ChurnLabel is defined by the absence
    of purchases in the window *after* the cutoff, while every feature is built
    from history up to the cutoff only. The earlier exclusion guarded against a
    recency-threshold label definition that this pipeline no longer uses.
    """
    feature_cols = CHURN_FEATURES
    target_col = "ChurnLabel"

    X = churn_df[feature_cols].copy()
    y = churn_df[target_col].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    candidates = _churn_candidates()

    metrics: Dict[str, Dict[str, float]] = {}
    fitted_models: Dict[str, Pipeline] = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for model_name, estimator in candidates.items():
        pipe = Pipeline([
            ("preprocessor", _churn_preprocessor()),
            ("model", estimator),
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]

        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)

        metrics[model_name] = {
            "Accuracy": float(accuracy_score(y_test, pred)),
            "Precision": float(precision_score(y_test, pred, zero_division=0)),
            "Recall": float(recall_score(y_test, pred, zero_division=0)),
            "F1": float(f1_score(y_test, pred, zero_division=0)),
            "ROC_AUC": float(roc_auc_score(y_test, proba)),
            "BrierScore": float(brier_score_loss(y_test, proba)),
            "CV_ROC_AUC_mean": float(np.mean(cv_auc)),
            "CV_ROC_AUC_std": float(np.std(cv_auc)),
        }
        fitted_models[model_name] = pipe

    # Single selection criterion, returned to the caller so the recorded model
    # name can never disagree with the pipeline that was actually saved.
    best_name = max(metrics, key=lambda name: metrics[name]["ROC_AUC"])
    best_model = fitted_models[best_name]

    return best_model, metrics, best_name, X


def _save_elbow_and_cluster_plot(rfm_df: pd.DataFrame, inertia_by_k: Dict[int, float], models_dir: Path) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)

    elbow_path = models_dir / "elbow_plot.png"
    plt.figure(figsize=(8, 5))
    ks = sorted(inertia_by_k.keys())
    vals = [inertia_by_k[k] for k in ks]
    plt.plot(ks, vals, marker="o")
    plt.title("Elbow Method for K-Means")
    plt.xlabel("K")
    plt.ylabel("Inertia")
    plt.tight_layout()
    plt.savefig(elbow_path)
    plt.close()

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    points = pca.fit_transform(rfm_df[["Recency", "Frequency", "Monetary"]])

    cluster_path = models_dir / "rfm_clusters_2d.png"
    plt.figure(figsize=(8, 6))
    plt.scatter(points[:, 0], points[:, 1], c=rfm_df["Cluster"], cmap="viridis", s=20)
    plt.title("Customer Clusters (PCA 2D)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.tight_layout()
    plt.savefig(cluster_path)
    plt.close()


def _pipeline(preprocessor: ColumnTransformer, estimator: object) -> Pipeline:
    return Pipeline([("preprocessor", preprocessor), ("model", clone(estimator))])


def _predict_clv(model: object, rows: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict(rows), 0.0, None)


def _predict_churn(model: object, rows: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(rows)[:, 1]


def _choose_and_fit(
    panel: pd.DataFrame,
    current: pd.DataFrame,
    candidates: Dict[str, object],
    statistical_models: Dict[str, Callable[[], object]],
    baselines: Dict,
    preprocessor: Callable[[], ColumnTransformer],
    features: list[str],
    target: str,
    predict: Callable[[Pipeline, pd.DataFrame], np.ndarray],
    score: Callable,
    metric: str,
    cutoffs: list[pd.Timestamp],
    horizon_days: int,
) -> Tuple[object, list[str], Dict[str, Dict[str, float]], str, pd.DataFrame]:
    """Compare over time, choose on validation, then refit on all available data.

    `statistical_models` (BG/NBD and its blend) compete on equal terms with the
    machine-learning `candidates`, and win ties. They also learn from the
    unlabelled histories of the customers being scored, so the live version sees
    `current`. The winner is refitted on every cutoff. `baselines` are for
    comparison and never go live.

    Returns the model, the columns it reads, all metrics, its name, and the score
    of every model at every cutoff.
    """

    def as_fit_predict(estimator: object) -> Callable:
        def fit_predict(train: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
            model = _pipeline(preprocessor(), estimator)
            model.fit(train[features], train[target])
            return predict(model, rows[features])

        return fit_predict

    def as_statistical_model(create: Callable[[], object]) -> Callable:
        return lambda train, rows: predict(
            create().fit_over_time(train, train[target], rows), rows
        )

    models = {
        **baselines,
        **{name: as_statistical_model(create) for name, create in statistical_models.items()},
        **{name: as_fit_predict(e) for name, e in candidates.items()},
    }
    results = evaluate_over_time(panel, models, target, score, cutoffs, horizon_days)
    summary = summarise(results)
    best = select_model(summary, [*statistical_models, *candidates], metric)

    if best in statistical_models:
        winner = statistical_models[best]().fit_over_time(panel, panel[target], current)
        return winner, list(winner.feature_columns), summary, best, results

    final = _pipeline(preprocessor(), candidates[best])
    final.fit(panel[features], panel[target])
    return final, features, summary, best, results


def score_customers(
    features: pd.DataFrame,
    segments: pd.DataFrame,
    clv_model: object,
    clv_features: list[str],
    churn_model: object,
    churn_features: list[str],
    high_clv_threshold: float | None = None,
) -> Tuple[pd.DataFrame, float]:
    """Score every customer as they stand now.

    Takes the same features the feature store serves, so the dashboard totals
    and the per-customer pages agree. The default high-value threshold is the
    top quarter of these scores.
    """
    scored = features[["CustomerID"] + CLV_NUMERIC_FEATURES].copy()
    scored["PredictedCLV"] = _predict_clv(clv_model, features[clv_features])
    scored["ChurnProbability"] = _predict_churn(churn_model, features[churn_features])
    scored = scored.merge(segments[["CustomerID", "ClusterLabel"]], on="CustomerID", how="left")

    if high_clv_threshold is None:
        high_clv_threshold = float(np.percentile(scored["PredictedCLV"], 75))

    scored["RecommendedActions"] = [
        "; ".join(make_recommendation_actions(label, float(clv), float(churn), high_clv_threshold))
        for label, clv, churn in zip(
            scored["ClusterLabel"], scored["PredictedCLV"], scored["ChurnProbability"]
        )
    ]
    return scored, high_clv_threshold


def _save_model(
    task: str,
    explain: Callable,
    model: object,
    current: pd.DataFrame,
    features: list[str],
    models_dir: Path,
    details: Dict,
) -> None:
    """Write one model with its SHAP importance and explanation background."""
    latest = current[features]
    importance = explain(
        model=model,
        X_sample=latest.sample(min(600, len(latest)), random_state=RANDOM_STATE),
        top_n=3,
    )["feature_importance"]
    importance.to_csv(models_dir / f"{task}_feature_importance.csv", index=False)
    save_feature_importance_plot(
        importance,
        models_dir / f"{task}_shap_importance.png",
        title=f"{'CLV' if task == 'clv' else 'Churn'} SHAP Feature Importance",
    )
    joblib.dump(
        {
            "model": model,
            "feature_columns": features,
            # Reference distribution for single-customer SHAP at inference time.
            "background_sample": latest.sample(
                min(200, len(latest)), random_state=RANDOM_STATE
            ),
            **details,
        },
        models_dir / f"{task}_model_artifacts.joblib",
        compress=ARTIFACT_COMPRESSION,
    )


def train_all_models(processed_csv: Path, models_dir: Path, horizon_days: int) -> Dict:
    """Train, evaluate and save every model, then score all current customers."""
    ledger_path = ledger_path_for(processed_csv)
    if not ledger_path.exists():
        raise FileNotFoundError(
            f"{ledger_path} not found. Run project/src/data_preprocessing.py first: "
            "training needs cancellation dates, which the processed CSV does not carry."
        )
    ledger = load_ledger(ledger_path)
    transactions = net_transactions(ledger)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Module 1: RFM clustering
    segments, clustering = run_rfm_clustering(transactions)
    _save_elbow_and_cluster_plot(segments, clustering.inertia_by_k, models_dir)
    joblib.dump(
        {
            "scaler": clustering.scaler,
            "model": clustering.model,
            "label_map": clustering.label_map,
            "inertia_by_k": clustering.inertia_by_k,
        },
        models_dir / "rfm_kmeans_artifacts.joblib",
        compress=ARTIFACT_COMPRESSION,
    )
    segments.to_csv(models_dir / "customer_segments.csv", index=False)

    cutoffs = temporal_cutoffs(
        ledger["InvoiceDate"].min(), ledger["InvoiceDate"].max(), horizon_days
    )
    learn_from = training_cutoffs(cutoffs, ledger["InvoiceDate"].min())
    panel = build_panel(ledger, learn_from, horizon_days)
    current = build_customer_aggregates(transactions)

    # Module 2: CLV regression
    clv_model, clv_features, clv_summary, best_clv, clv_results = _choose_and_fit(
        panel, current, _clv_candidates(),
        {"BGNBD_GammaGamma": lambda: BgNbdClvModel(horizon_days)},
        clv_baselines(horizon_days), _clv_preprocessor,
        CLV_FEATURES, "FutureRevenue", _predict_clv, clv_metrics, metric="SpearmanR",
        cutoffs=cutoffs, horizon_days=horizon_days,
    )

    # Module 3: Churn classification
    churn_model, churn_features, churn_summary, best_churn, churn_results = _choose_and_fit(
        panel, current, _churn_candidates(),
        {
            "BGNBD": lambda: BgNbdChurnModel(horizon_days),
            "BGNBD_Logistic_blend": lambda: BgNbdLogisticBlend(horizon_days, CHURN_FEATURES),
        },
        churn_baselines(), _churn_preprocessor,
        CHURN_FEATURES, "ChurnLabel", _predict_churn, churn_metrics, metric="ROC_AUC",
        cutoffs=cutoffs, horizon_days=horizon_days,
    )

    predictions, high_clv_threshold = score_customers(
        current, segments, clv_model, clv_features, churn_model, churn_features
    )
    predictions.to_csv(models_dir / "customer_predictions.csv", index=False)

    _save_model(
        "clv", explain_clv_prediction, clv_model, current, clv_features, models_dir,
        {"best_model": best_clv, "metrics": clv_summary, "high_clv_threshold": high_clv_threshold},
    )
    _save_model(
        "churn", explain_churn_prediction, churn_model, current, churn_features, models_dir,
        {"best_model": best_churn, "metrics": churn_summary, "threshold_days": horizon_days},
    )
    pd.concat(
        [clv_results.assign(Task="clv"), churn_results.assign(Task="churn")]
    ).to_csv(models_dir / "evaluation_by_cutoff.csv", index=False)

    report = {
        "evaluation": {
            "method": "Fitted on earlier cutoffs, scored on later ones. Val_* metrics choose "
                      "the model; the rest come from the final cutoff.",
            "horizon_days": int(horizon_days),
            "validation_cutoffs": [str(c.date()) for c in cutoffs[1:-1]],
            "test_cutoff": str(cutoffs[-1].date()),
            "scored_as_of": str(transactions["InvoiceDate"].max().date()),
        },
        "rfm": {
            "optimal_k": int(clustering.model.n_clusters),
            "label_map": clustering.label_map,
        },
        "clv": {"best_model": best_clv, "metrics": clv_summary},
        "churn": {
            "best_model": best_churn,
            "threshold_days": int(horizon_days),
            "metrics": churn_summary,
        },
    }

    _save_json(report, models_dir / "training_report.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train customer analytics models")
    parser.add_argument(
        "--processed_csv",
        type=Path,
        default=Path("project/data/processed_online_retail_II.csv"),
        help="Processed transactions CSV path",
    )
    parser.add_argument(
        "--models_dir",
        type=Path,
        default=Path("project/models"),
        help="Directory where model artifacts will be saved",
    )
    parser.add_argument(
        "--horizon_days",
        type=int,
        default=90,
        help="Days ahead that both CLV and churn are predicted for",
    )
    args = parser.parse_args()

    report = train_all_models(
        processed_csv=args.processed_csv,
        models_dir=args.models_dir,
        horizon_days=args.horizon_days,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
