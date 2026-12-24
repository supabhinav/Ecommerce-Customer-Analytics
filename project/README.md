# E-Commerce Customer Analytics Platform

End-to-end customer intelligence pipeline built on the Online Retail II dataset.

This project combines:
1. Unsupervised learning for customer segmentation (RFM + K-Means)
2. Supervised regression for Customer Lifetime Value (CLV)
3. Supervised classification for churn prediction
4. Rule-based business recommendations
5. SHAP-powered explainability for model transparency
6. Interactive Streamlit dashboard for business users

---

## 1. Problem Statement

E-commerce teams need one unified platform that answers four practical questions:

1. Which customer segment does a user belong to?
2. What future value (CLV) can we expect from this customer?
3. What is the probability this customer churns?
4. What action should the business take now?

This repository solves all four in one pipeline and exposes outputs through a dashboard.

---

## 2. Dataset

**Not required to run the service.** The feature store (~1 MB of parquet) is
committed and is what the API and dashboard read. The source CSV is only needed
to retrain or to rebuild the feature store, and is fetched with:

```bash
python scripts/get_data.py
```

The ~80 MB processed CSV is deliberately **not** tracked in git: it is fully
derivable, and committing it put it in every clone permanently.

- Source: Online Retail II from the UCI Machine Learning Repository, downloaded
  automatically. No account is needed.
- Manual alternative: https://www.kaggle.com/datasets/mashlyn/online-retail-ii-uci
- File location: project/data/online_retail_II.csv
- Core columns used:
  - Invoice
  - StockCode
  - Description
  - Quantity
  - InvoiceDate
  - Price
  - Customer ID
  - Country


---

## 3. End-to-End Architecture

Training and feature materialisation run offline. The request path does no data
scanning: it is a keyed lookup plus a model call.

```text
              OFFLINE (batch)                          ONLINE (request path)
 ┌────────────────────────────────────────┐     ┌──────────────────────────────┐
 │ raw CSV (90 MB)                        │     │ Streamlit dashboard          │
 │     ↓ data_preprocessing.py            │     │     │ HTTP                   │
 │ processed transactions                 │     │     ↓                        │
 │     ↓ feature_engineering.py           │     │ FastAPI /v1/predict/{id}     │
 │ RFM + behavioural features             │     │         /v1/health           │
 │     ↓ train_models.py                  │     │         /v1/model-info       │
 │ ├── KMeans segmentation                │     │         /v1/metrics          │
 │ ├── CLV regression   (log1p / 2-stage) │     │     ↓                        │
 │ └── Churn classifier (OOF CLV feature) │     │ PredictionService            │
 │     ↓ build_feature_store.py           │     │     ↓                        │
 │ features.parquet (357 KB) ─────────────┼────▶│ FeatureStore   O(1) lookup   │
 │ dashboard aggregates                   │     │ model artifacts (cached)     │
 │ model_registry.json       ─────────────┼────▶│ SHAP explainer               │
 └────────────────────────────────────────┘     │     ↓                        │
                                                │ prediction history (audit)   │
                                                └──────────────────────────────┘
```

### 3.1 Layering

| Layer | Modules | Responsibility |
|---|---|---|
| API | `src/api/` | HTTP contract, validation, DI, error translation |
| Service | `src/services/` | Scoring orchestration, prediction audit log |
| Data access | `feature_store.py`, `analytics_store.py`, `registry.py` | Materialised reads |
| Domain | `feature_engineering.py`, `recommendation_engine.py`, `explainability.py` | Business logic |
| Training | `train_models.py`, `build_feature_store.py` | Offline batch |

Dependencies point inward: API depends on services, services on data access and
domain, and the domain layer imports nothing from the API. Collaborators are
injected through a container on `app.state`, so no module reaches for a
singleton and every layer is testable in isolation.

---

## 4. Project Structure

```text
project/
├── app/
│   ├── streamlit_app.py        # dashboard: picks API or embedded backend
│   └── api_client.py           # typed wrapper over the scoring API
├── src/
│   ├── api/
│   │   ├── main.py             # application factory, middleware, lifespan
│   │   ├── routes.py           # versioned endpoints
│   │   ├── schemas.py          # Pydantic request/response contract
│   │   ├── dependencies.py     # DI container
│   │   └── errors.py           # domain exception -> HTTP translation
│   ├── services/
│   │   ├── prediction_service.py
│   │   └── history_service.py
│   ├── config.py               # Pydantic Settings
│   ├── logging_config.py       # structured JSON logging
│   ├── feature_store.py
│   ├── analytics_store.py
│   ├── registry.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── explainability.py
│   ├── recommendation_engine.py
│   ├── assistant.py
│   ├── product_recommender.py
│   ├── campaign.py
│   ├── live_orders.py
│   ├── postgres_orders.py
│   ├── warehouse.py
│   ├── worker.py
│   ├── train_models.py
│   ├── build_feature_store.py
│   └── predict.py              # retained CLI entry point
├── tests/                      # 93 tests
├── benchmarks/
├── models/                     # artifacts + training_report + registry
├── feature_store/              # generated parquet
└── notebooks/
```

---

## 5. Technology Stack

### Core Language
- Python 3.11 (pinned in `runtime.txt`; also verified on 3.11–3.14)

> macOS note: XGBoost needs the OpenMP runtime. If `import xgboost` fails with
> `Library not loaded: @rpath/libomp.dylib`, run `brew install libomp`.

### Data and ML Libraries
- pandas, numpy
- scikit-learn
- xgboost
- joblib
- shap (installed for explainability extensions)

### Visualization and UI
- matplotlib, seaborn
- plotly
- streamlit

### Notebook Environment
- jupyter

---

## 6. How the System Works (Detailed)

### 6.1 Data Preprocessing
Implemented in src/data_preprocessing.py

Pipeline logic:
1. Load CSV with tolerant parsing for malformed lines
2. Validate expected schema
3. Convert date and numeric fields
4. Remove null-critical rows
5. Remove invoices exported twice where the two yearly extracts overlap
6. Remove postage, fees, manual adjustments, vouchers and test entries
7. Match each cancellation to the purchase it reverses and remove those units
8. Create engineered columns:
  - CustomerID (integer normalized from Customer ID)
  - TotalAmount = Quantity × Price
9. Save three files

Output artifacts in project/data:
- processed_online_retail_II.csv: net purchases, for reporting
- processed_online_retail_II_ledger.csv: purchases with cancellation dates, for
  training. Features at a cutoff only use cancellations known by that date.
- data_quality.json: what was removed and how much it was worth

### 6.2 Feature Engineering
Implemented in src/feature_engineering.py

Shared customer-level features:
- Recency, Frequency, Monetary
- AverageBasketSize, PurchaseFrequency
- Tenure (days since first purchase)
- AvgInterPurchaseDays (mean gap between purchase occasions)
- DistinctProducts (unique stock codes bought)
- AvgItemsPerInvoice
- RecentRevenueShare (share of spend in the trailing 90 days of history)
- Country

Every feature is computed from history up to the cutoff date only.

Additional feature datasets:
- CLV dataset with FutureRevenue target (next 90 days window)
- Churn dataset with ChurnLabel set from the post-cutoff purchase window

### 6.3 Module 1: RFM Clustering
1. Build customer RFM
2. Take logs, then standardize. On the raw scale 21 very large customers formed
   their own cluster and everyone else shared two
3. Train K-Means with five clusters. The elbow plot is still saved for reference
4. Name each cluster by its average recency, frequency and spend:
  - Champions: buy often, spend most, ordered recently
  - Loyal Customers: order regularly, a step below Champions
  - New Customers: ordered recently, but only once or twice
  - At Risk: used to order, now quiet for months
  - Lost Customers: usually one small order, long ago

Segments were compared by how much of customers' next 90 days they explain, averaged
over five past dates:

| Segments | Later churn explained | Later spend explained (log) |
|---|---|---|
| Three, raw scale (before) | 10% | 12% |
| Four, log scale | 21% | 26% |
| **Five, log scale** | **22%** | **28%** |
| Six, log scale | 22% | 28% |

Saved outputs:
- rfm_kmeans_artifacts.joblib
- customer_segments.csv
- elbow_plot.png
- rfm_clusters_2d.png

### 6.4 Module 2: CLV Regression
Target:
- FutureRevenue over next 90 days

Features:
- The full behavioural feature set from 6.2
- Country (one-hot encoded)

Models trained:
- Linear Regression on the raw target (retained as the original baseline)
- Random Forest and XGBoost on a log1p target
- Two-stage zero-inflated model: P(purchase) x E[spend | purchase]

Metrics:
- Spearman rank correlation, top-decile lift (selection)
- MAE, RMSE, R2, 5-fold CV R2 (reported)

Best model selection criterion:
- Maximum mean validation Spearman correlation across cutoffs

Saved outputs:
- clv_model_artifacts.joblib
- clv_feature_importance.csv

### 6.5 Module 3: Churn Classification
Label definition:
- ChurnLabel = 1 if the customer made no purchase in the `threshold_days`
  window after the cutoff date (default 90 days)

Features:
- The full behavioural feature set from 6.2
- PredictedCLV and ClusterLabel are no longer inputs: at scoring time they came
  from differently fitted models than at training time

Models trained:
- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier (if available)

Metrics:
- Accuracy, Precision, Recall, F1
- ROC-AUC, 5-fold CV ROC-AUC
- Brier score (calibration)

Best model selection criterion:
- Maximum mean validation ROC-AUC across cutoffs, returned by the trainer so the recorded name cannot diverge
  from the pipeline actually saved

Saved outputs:
- churn_model_artifacts.joblib
- churn_feature_importance.csv

### 6.6 Business Recommendation Layer
Implemented in src/recommendation_engine.py. The API, the saved predictions and every
dashboard page use the same rules, and each customer gets one action.

The first matching rule wins:
1. Churn risk above 70% and £1,000 or more spent so far → High Priority Retention
2. Predicted to spend £2,000 or more in 90 days → VIP Customer
3. Churn risk above 70% → Offer Discount
4. At Risk segment → Send Retention Campaign
5. New Customers segment → Encourage Next Order
6. Otherwise → Normal Engagement

Rule 1 looks at past spend because predicted spend already allows for the customer
leaving, so nobody at high risk has a high prediction. It used to require both, and no
customer ever matched. A test now checks that each rule applies to real customers.

The spending limits are judgement calls, not tuned values: the data has no record of
past campaigns, so it cannot show which action works best.

Output fields:
- CustomerSegment
- PriorityLevel
- RecommendedAction

### 6.7 Explainability
Implemented in src/explainability.py and integrated in both training and prediction flow.

Capabilities:
1. Global explainability artifacts
  - SHAP importance summary for CLV model
  - SHAP importance summary for churn model
2. Per-customer explanations at inference time
  - Top SHAP contributing features for CLV
  - Top SHAP contributing features for churn
  - Human-readable explanation strings for dashboard users

Saved outputs:
- clv_feature_importance.csv
- churn_feature_importance.csv
- clv_shap_importance.png
- churn_shap_importance.png

---

## 7. Streamlit Dashboard

Eleven pages. The dashboard holds no model code: it reads precomputed aggregates
and calls the API over HTTP.

| Page | Contents |
|---|---|
| Executive Dashboard | Revenue and customer KPIs, revenue trend, revenue by country, segment mix, churn distribution, top customers, recommended focus, revenue at risk |
| Overview | Headline KPIs and monthly revenue |
| Customer 360 | Profile, monthly spend and orders, top products, segment, CLV, churn, SHAP explanation, recommended action |
| Ask Your Data | Answers typed questions from a fixed list of approved figures, and refuses anything it does not fully understand |
| Segmentation | Size, revenue share, typical customer and churn risk of each segment, and an RFM scatter |
| Cohorts & Retention | How many new customers buy again, and what they go on to spend, by joining month |
| Returns | Return rate over time, time to return, and the products and customers behind it |
| SQL Reports | Nine business questions with the answer, a chart and the SQL behind it |
| Product Picks | Products to suggest to each customer with the reason, and products bought by the same people |
| Campaign Planner | Who to contact within a budget, expected profit, break-even rate and test size |
| CLV Prediction | Per-customer CLV with SHAP panel |
| Churn Prediction | Per-customer churn with risk gauge and SHAP panel |
| Recommendations | Unified decision output |
| What-if Simulator | Adjust Recency / Frequency / Monetary and rescore against a baseline |
| Prediction History | Filterable audit log with CSV export |

The sidebar shows API connection state and the deployed model version, so a
broken backend is visible immediately rather than as a failed page.

**What-if is read-only.** Simulations are hypotheticals, not predictions the
system made, so they are never written to the audit log — a test pins this.

### 7.1 Output Contract

The dashboard consumes the API response, not a Python dict. The authoritative
contract is `src/api/schemas.py`, rendered at `/docs`:

| Field | Meaning |
|---|---|
| `customer_id` | Scored customer |
| `cluster_label` | RFM segment |
| `predicted_clv` | Expected revenue, next 90 days |
| `churn_probability` | 0-1 |
| `decision` | `customer_segment`, `priority_level`, `recommended_action` |
| `recommendation_actions` | Rule-engine action list |
| `explanations` | Human-readable CLV and churn reasons |
| `shap_top_features` | Top contributors per task, with sign |
| `model_version` | Registry version that produced this |
| `latency_ms` | Server-side scoring time |

---

### 7.2 Evaluation

Implemented in src/evaluation.py. Models are fitted on earlier cutoffs and scored
on later ones, 90 days apart. The mean validation score chooses the model; the
final cutoff is reported and never used to choose. Every model is compared with
simple baselines (src/baselines.py): recency alone and past spending rate.

For churn, a blend of BG/NBD and logistic regression (src/churn_blend.py) competes
too. The churn models also read recent activity: orders and spend in 30 to 365 day
windows, order rhythm, and orders in the same season last year.

BG/NBD with Gamma-Gamma, a statistical model of purchase timing and spend, competes
as a full candidate and goes live when it wins on validation. Its explanations are
exact Shapley values. The what-if page translates changes in recency, orders and
spend into its inputs (see src/what_if.py for the assumptions).

---

## 8. How to Run Locally

To rebuild everything from the raw CSV in one command:

```bash
python scripts/run_pipeline.py --download
```

The Retrain workflow on GitHub does the same and offers the results as a download.
The separate steps are below.

Run from the repository root.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

### Step 1: Preprocess

```bash
python project/src/data_preprocessing.py \
  --input_csv project/data/online_retail_II.csv \
  --output_csv project/data/processed_online_retail_II.csv
```

### Step 2: Train

```bash
python project/src/train_models.py \
  --processed_csv project/data/processed_online_retail_II.csv \
  --models_dir project/models \
  --horizon_days 90
```

### Step 3: Materialise the feature store and registry

Required before the API will serve. Builds `features.parquet`, the dashboard
aggregates, and `model_registry.json`.

```bash
python project/src/build_feature_store.py
```

### Step 4: Run the service and dashboard

```bash
# Terminal 1
uvicorn src.api.main:app --app-dir project --port 8000

# Terminal 2
streamlit run project/app/streamlit_app.py
```

API docs at http://localhost:8000/docs, dashboard at http://localhost:8501.

---

## 9. Docker

Both services run from one image: the FastAPI scoring service and the Streamlit
dashboard that consumes it over HTTP.

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| API docs (Swagger) | http://localhost:8000/docs |
| Health | http://localhost:8000/v1/health |
| Dashboard | http://localhost:8501 |

The dashboard waits on the API healthcheck before starting, and prediction
history is persisted to a named volume so the audit log survives restarts.

**Verified on Docker 29.6.2 / Compose v5.3.1 (arm64):** image builds, both
containers reach healthy, predictions serve end to end, XGBoost imports
(`libgomp1` present), the container runs as non-root `appuser` (uid 1000), and
history survives `docker compose restart`.

The image deliberately excludes `project/data`. Inference reads the feature
store, so the 80 MB CSV never ships.

---

---

## 10. Notebooks

- notebooks/eda.ipynb: data understanding and quality checks
- notebooks/rfm_clustering.ipynb: clustering workflow
- notebooks/clv_regression.ipynb: CLV modeling experiments
- notebooks/churn_classification.ipynb: churn modeling experiments

---

## 11. Deployment (Streamlit Cloud)

Live app: https://abhinavjha-customer-intelligence.streamlit.app

| Setting | Value |
|---|---|
| Branch | `main` |
| Main file path | `project/app/streamlit_app.py` |

No dataset upload is needed. The committed feature store (~1 MB of parquet) and
compressed model artifacts are everything inference reads.

**Two things this deployment depends on, both learned the hard way:**

*One requirements file.* Streamlit Cloud resolves the `requirements.txt` nearest
the main module, not the repository root. A stale `project/app/requirements.txt`
predating the API work was picked up and the app died at import with
`ModuleNotFoundError: No module named 'pydantic'`. There is now exactly one
requirements file, at the root.

*Embedded scoring.* Streamlit Community Cloud runs a single process and cannot
host the FastAPI service alongside the dashboard. The dashboard probes for the
API at startup and falls back to `app/local_backend.py`, which drives the same
`PredictionService` in-process. The sidebar reports which mode is active. Under
`docker compose` the API is reachable and is used instead.

To point the dashboard at a separately hosted API, set `API_BASE_URL` in the
Streamlit Cloud app secrets.

Note: Streamlit Cloud currently ignores `runtime.txt` and provisions Python
3.14, so the deployed environment differs from the pinned 3.11 in the Docker
image. Both are exercised by CI.

---

## 12. Performance

Measured with `python project/benchmarks/benchmark.py`, 60 runs per path.

| Path | Mean | Median | p95 |
|---|---|---|---|
| Legacy (re-read CSV per call) | 1586.5 ms | 1574.4 ms | 1624.9 ms |
| Feature store + SHAP | 426.6 ms | 421.0 ms | 482.7 ms |
| Feature store, no SHAP | 57.8 ms | 57.9 ms | 60.5 ms |

**3.7x faster end to end, or 27x with `include_explanations: false`.**

| | Before | After |
|---|---|---|
| Inference data file | 79.9 MB CSV | 357 KB parquet |
| Tracked repo size | ~151 MB | **20.3 MB** |
| Feature lookup | full re-aggregation of ~800k rows | O(1) dict lookup |

Model artifacts are stored with `compress=3`, which cuts them from 70.7 MB to
17.6 MB (4.0x) and leaves predictions byte-identical; the cost is a ~1.5 s
one-time load at startup, not per request.

Inside Docker on macOS, steady state is ~550 ms with SHAP and ~75 ms without —
roughly 25% above native, which is Docker Desktop VM overhead. The first request
after start is slower (~1 s) while caches warm.

**Honest reading of these numbers.** The feature store removed data loading from
the request path entirely; what remains is SHAP, which is now ~85% of a fully
explained request. The 3.7x figure is the honest end-to-end number, and the 27x
figure is what the same service does when a caller does not need explanations.

---

## 13. Tests

```bash
pip install -r requirements-dev.txt
pytest                          # 60 tests
pytest --cov=src                # with coverage
```

Run from the repository root. CI runs the same command on Python 3.11 and 3.12
(`.github/workflows/ci.yml`).

| File | What it protects |
|---|---|
| `test_leakage.py` | The temporal boundary: features come from history before the cutoff, labels from the window after it |
| `test_explainability.py` | SHAP contributions are non-zero for single-customer scoring |
| `test_train_models.py` | Selection metrics and the zero-inflated two-stage estimator |
| `test_feature_engineering.py` | RFM arithmetic, segment naming, and that a few huge customers do not take over a segment |
| `test_live_orders.py` | Orders are never lost or counted twice, live features equal a batch rebuild, and the key is required |
| `test_warehouse.py` | SQL answers equal separate Python calculations, on SQLite and Postgres, and each data check can fail |
| `test_growth.py` | Product picks, campaign profit worked out by hand, budget, hold-out and break-even |
| `test_assistant.py` | Assistant answers match the tables, and unclear or unsupported questions are refused |
| `test_data_preprocessing.py` | Returns, nulls and unparseable dates are removed |
| `test_recommendation_engine.py` | Rule precedence, and that every rule applies to real customers |
| `test_predict_integration.py` | End-to-end scoring against the committed artifacts |

Two tests exist because the corresponding bugs actually shipped, and neither
would have been caught by an accuracy metric:

- **Per-customer SHAP returned all zeros.** Single-row scoring passed that row
  as its own SHAP background, so every contribution cancelled to zero while the
  dashboard kept rendering a confident-looking explanation panel.
- **Churn features could silently absorb the label window.** A one-line change
  from `history` to the full frame reintroduces it; `test_leakage.py` fails with
  the observed and expected spend rather than a generic assertion error.

---

## 14. Results

Numbers below come from `project/models/training_report.json`, written by
`scripts/run_pipeline.py`. Validation is the mean over four periods and chooses the
model. The final test is the 90 days from 10 September 2011 and plays no part in
that choice. Scores for every period are in `models/evaluation_by_cutoff.csv`.

### Churn (best: BG/NBD + logistic regression)

| Model | ROC-AUC, validation | ROC-AUC, final test | Brier, final test |
|---|---|---|---|
| **BG/NBD + logistic regression** | **0.788** | **0.808** | **0.185** |
| BG/NBD | 0.781 | 0.801 | 0.186 |
| Logistic regression | 0.768 | 0.799 | 0.192 |
| XGBoost | 0.761 | 0.801 | 0.191 |
| Random forest | 0.751 | 0.794 | 0.190 |
| Recency only (baseline) | 0.721 | 0.762 | - |

Earlier revisions of this README reported 0.813 from a random 20% split. That is an
easier test on uncorrected data, so the two numbers are not comparable. Still
earlier claims of 0.879 and 0.969 were leakage: `PredictedCLV`, trained on revenue
from the same window as the churn label, was an input. The churn model no longer
uses it.

### CLV (best: BG/NBD with Gamma-Gamma)

| Model | Spearman, validation | Spearman, final test | Top-decile lift, final test | Predicted / actual |
|---|---|---|---|---|
| **BG/NBD with Gamma-Gamma** | **0.505** | **0.576** | **5.98x** | 0.64 |
| XGBoost on log target | 0.485 | 0.572 | 5.83x | 0.24 |
| Two-stage XGBoost | 0.485 | 0.565 | 5.94x | 0.50 |
| Spend rate so far (baseline) | 0.481 | 0.539 | 5.88x | 0.90 |
| Random forest on log target | 0.479 | 0.537 | 5.76x | 0.26 |
| Linear regression | 0.464 | 0.490 | 5.85x | 0.75 |

Read the lift figure as: **the top 10% of customers this model flags go on to spend
about 6 times the average customer.** The spend-rate baseline is nearly as good at
that, so the model's advantage is in ranking everyone else.

**Why models are chosen on ranking.** Future revenue is extreme-tailed, so RMSE and
R2 mostly reflect a few very large customers. VIP flags, priority order and campaign
targeting all use the ranking.

**Known limits**

- Predicted CLV totals 64% of actual revenue in the final test, which runs into the
  Christmas season, and 120% on average in validation. Do not use it as a forecast.
- The final test had fewer churners than predicted (predicted / actual 1.17).
- No customer currently has both churn risk above 0.7 and predicted CLV above
  5,000, so any rule needing both never applies.

---

## 15. Troubleshooting

1. Dashboard opens but shows warning about missing artifacts
  - Run the training step first to generate files in project/models

2. Module not found errors
  - Ensure virtual environment is active
  - Reinstall dependencies from project/requirements.txt

3. Streamlit port issue
  - Use a custom port:
    streamlit run project/app/streamlit_app.py --server.port 8503

4. Dataset not found
  - Confirm project/data/online_retail_II.csv exists

---

## 16. Current Status

Implemented and connected end-to-end:
1. Data preprocessing
2. RFM clustering
3. CLV regression
4. Churn classification
5. Recommendation engine
6. SHAP explainability (global + per-customer)
7. Streamlit dashboard (Feature 3 upgraded UI)

This means you can now enter a Customer ID in the dashboard and directly get:
- Cluster label
- Predicted CLV
- Churn probability
- Recommended action
