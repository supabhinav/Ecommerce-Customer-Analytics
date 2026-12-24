# E-Commerce Customer Analytics Platform

[![CI](https://github.com/supabhinav/Ecommerce-Customer-Analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/supabhinav/Ecommerce-Customer-Analytics/actions/workflows/ci.yml)

Turns two years of online retail transactions into customer segments, churn risk, lifetime value and suggested actions. Predictions are served by a FastAPI backend and explored in a Streamlit dashboard.

**[Open the live dashboard](https://abhinavjha-customer-intelligence.streamlit.app)**

![Executive dashboard with revenue, customers, orders and revenue by country](assets/executive-dashboard.jpg)

## Results

Models are trained on earlier periods and scored on later ones. Four validation periods choose the model, and the final 90 days (from 10 September 2011) are only used to report these scores.

| Task | Metric | Validation | Final 90 days |
|---|---|---:|---:|
| Churn prediction | ROC-AUC | 0.788 | 0.808 |
| Customer lifetime value (CLV) | Spearman correlation | 0.505 | 0.576 |
| Customer lifetime value (CLV) | Top-decile lift | 6.00× | 5.98× |

- **Churn:** an average of BG/NBD and logistic regression ranked customers best, ahead of XGBoost (0.801) and random forest (0.794). Ranking by recency alone scores 0.762.
- **CLV:** BG/NBD with Gamma-Gamma ranked customers best, though its lead over XGBoost is small (0.576 against 0.572).
- **Prioritisation:** the 10% of customers ranked highest went on to spend about 6 times the average customer.
- **Product picks:** 37.9% of customers who bought something new bought at least one of their 10 suggested products, against 29.7% when showing best sellers.

Full results are in [project/README.md](project/README.md) and [training_report.json](project/models/training_report.json).

## Screenshots

| SQL Reports: why revenue fell 2.3% | Campaign Planner: who is worth contacting |
|---|---|
| ![Bar chart of revenue gained and lost by type of customer](assets/sql-reports.jpg) | ![Campaign settings, expected profit and a comparison with simpler choices](assets/campaign-planner.jpg) |
| **Product Picks: suggestions with a reason** | **Segmentation: five customer groups** |
| ![Ten suggested products, each with the past purchase behind it](assets/product-picks.jpg) | ![Customers and share of revenue for each segment](assets/segmentation.jpg) |

## Features

**Understand customers**
- Executive dashboard with revenue, orders, countries and revenue at risk
- Customer profiles with segment, predictions and the reasons behind them (SHAP)
- Five segments based on recency, frequency and spend: Champions, Loyal, New, At Risk and Lost
- Cohort retention and returns analysis
- SQL reports that answer nine business questions, such as where growth came from, with data checks

**Decide what to do**
- Recommended next action and product picks for each customer
- Campaign planner that works within a budget, shows the win-back rate needed to break even, and keeps a control group
- Model Health page that replays a year of checks on the churn model: drift, accuracy, and what retraining would have gained
- One-page [Power BI dashboard](powerbi/README.md) on what changed in a year
- What-if simulator that rescores a customer after changing their inputs

**Work with the data**
- "Ask your data" answers questions from a fixed list of approved metrics. It uses rules, not a language model, and says so when it doesn't understand
- Live orders through `POST /v1/orders`, handled by a durable queue and workers. In a test with 3,000 orders and one of two workers killed partway, none were lost
- Prediction history, with PDF, Excel and CSV exports

[docs/INSIGHTS.md](docs/INSIGHTS.md) has the main business findings and suggested actions. [docs/DESIGN.md](docs/DESIGN.md) explains how the features work, what was measured and their limits.

## How it works

```text
Offline:  transactions -> cleaning -> features -> model training -> feature store and saved models
Online:   Streamlit dashboard -> FastAPI -> feature store lookup -> prediction, explanation, action
```

Features are prepared in advance, so scoring a customer is a lookup and a model call instead of a scan of every transaction.

**Stack:** Python, pandas, scikit-learn, XGBoost, SHAP, MLflow, SQL, Postgres, SQLite, FastAPI, Streamlit, Plotly, Parquet, pytest, Docker, GitHub Actions

## Run it locally

You need Python 3.11 or 3.12. The prepared feature store is included, so you don't need to download the dataset.

```bash
git clone https://github.com/supabhinav/Ecommerce-Customer-Analytics.git
cd Ecommerce-Customer-Analytics
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
```

Start the API:

```bash
uvicorn src.api.main:app --app-dir project --port 8000
```

Start the dashboard in a second terminal, with the same environment active:

```bash
streamlit run project/app/streamlit_app.py
```

- Dashboard: http://localhost:8501
- API documentation: http://localhost:8000/docs

Or run everything with Docker: `docker compose up --build`.

To control who can call the API, set `API_KEYS=dashboard:<key>,analyst:<key>` in `.env`, and `API_KEY=<key>` for the dashboard. Keys need 16 or more characters. Each client may make 300 requests a minute.

To compare training runs in MLflow:

```bash
python project/src/tracking.py
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

To accept live orders, set `ORDERS_API_KEY` (16 or more characters) in `.env`. Orders are queued in SQLite, or in Postgres when running with Docker.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/v1/predict/{customer_id}` | Score a customer |
| POST | `/v1/simulate/{customer_id}` | Score a customer with changed inputs |
| POST | `/v1/orders` | Send live orders |
| GET | `/v1/customers` | List customer IDs |
| GET | `/v1/customers/{customer_id}/profile` | Get a customer profile |
| GET | `/v1/history` | Prediction history |
| GET | `/v1/reports/customer/{customer_id}/pdf` | Customer PDF report |
| GET | `/v1/reports/customers/excel` | Customer analytics workbook |
| GET | `/v1/reports/history/excel` | Prediction history workbook |
| GET | `/v1/health`, `/v1/model-info`, `/v1/metrics` | Service status and model details |
| GET | `/v1/monitoring` | Drift and accuracy checks of the churn model |

When `API_KEYS` is set, send a key in the `X-API-Key` header. Only `/v1/health` works without one.

```bash
curl -X POST "http://localhost:8000/v1/predict/12748" \
  -H "Content-Type: application/json" \
  -d '{"include_explanations": true}'
```

## Tests

```bash
python -m pytest
```

## Limitations

- Predicted CLV totals 64% of actual revenue in the final period, which runs into the Christmas season. Use it to rank customers, not to forecast revenue.
- The churn model predicted 17% more churners than there were in the final period, so treat its probabilities as approximate.
- The data covers two years of one retailer, so results may not carry over to other shops.

## Author

Abhinav Jha, M.Tech CSE, NIT Silchar · [GitHub](https://github.com/supabhinav)
