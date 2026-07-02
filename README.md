# RetailPulse — Customer Analytics & Demand Forecasting Platform

End-to-end data science platform for retail demand forecasting, customer segmentation, churn prediction, and inventory optimization. Built for the Zidio Development Data Science & Analytics submission (March 2026 edition).

## Features

| ID | Capability | Description |
|----|-----------|-------------|
| F01 | Data Ingestion & Cleaning | Synthetic-data generator + cleaning pipeline simulating multi-source ETL |
| F02 | Customer Segmentation | RFM + K-Means clustering, auto-selects best k via silhouette score |
| F03 | Demand Forecasting | Prophet time-series forecasting per category, per-category changepoint tuning, discount-rate regressor |
| F04 | Churn Prediction | XGBoost classifier, class-weighted + recall-tuned threshold, out-of-fold scoring, real SHAP explainability |
| F05 | Inventory Optimization | Reorder-point and safety-stock recommendations from forecasted demand |
| F06 | Interactive Dashboard | Multi-tab Streamlit app with a shared design system: overview, forecasting, segmentation, churn, inventory, what-if |

## 🏗️ Architecture

```
Raw Data (CSV) ──▶ Cleaning & Feature Engineering ──▶ ┌─────────────────────┐
                                                        │   ML Pipeline       │
                                                        │  ├─ Segmentation    │
                                                        │  ├─ Forecasting     │
                                                        │  ├─ Churn Model     │
                                                        │  └─ Inventory Opt.  │
                                                        └─────────┬───────────┘
                                                                  │
                                MLflow Tracking ◀─────────────────┤
                                                                  ▼
                                                   Streamlit Dashboard (F06)
                                                                  │
                                              Docker ──▶ Kubernetes / Cloud
                                                                  │
                                         Prometheus + Grafana + Drift Monitor
```

## 🛠️ Tech Stack

Python 3.11 · Pandas/NumPy/Scikit-learn · Prophet · XGBoost + SHAP · Streamlit + Plotly · MLflow · Docker · GitHub Actions · PostgreSQL + Redis (compose stack) · PSI-based drift detection (lightweight Evidently-style check)

## 🚀 Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the synthetic retail dataset
python src/generate_data.py

# 3. Run the full ML pipeline (segmentation, forecasting, churn, inventory)
python src/run_pipeline.py
# Or run stages individually:
python src/segmentation.py
python src/forecasting.py
python src/churn_prediction.py
python src/inventory_optimization.py

# 4. Launch the dashboard
streamlit run dashboard/app.py

# 5. (Optional) Check for data drift
python src/drift_detection.py

# 6. (Optional) View MLflow experiment tracking UI
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## 🐳 Docker

```bash
docker build -f docker/Dockerfile -t retailpulse .
docker run -p 8501:8501 retailpulse

# Or bring up the full stack (dashboard + MLflow + Postgres + Redis):
docker compose -f docker/docker-compose.yml up
```

## 📈 Current Model Performance (synthetic demo dataset, reproduced by actually running the pipeline)

| Model | Metric | Result | Target | Note |
|-------|--------|--------|--------|------|
| Demand Forecasting (Prophet) | MAPE (overall) | **27.2%** | ≤ 12% | see "Known limitations" — the 12.7% previously reported in this repo did not reproduce |
| Churn Prediction (XGBoost) | AUC-ROC | **0.84** | ≥ 0.88 | up from 0.76 after class-weighting + new features |
| Churn Prediction (XGBoost) | Recall (churned class) | **0.70** | ≥ 0.70 | up from 0.36 — the model was previously missing 2/3 of real churners |
| Churn Prediction (XGBoost) | Precision@top20% | **0.63** | ≥ 0.75 | up from 0.48 |
| Customer Segmentation | Silhouette score | **0.47** | n/a | unchanged |
| Pipeline runtime | Daily batch | **~60s** (demo data, single machine) | < 5 min | forecasting grid search adds runtime vs. the single-config version |

### ⚠️ Known limitations (read before trusting the numbers above)

- **Forecast MAPE was previously mis-reported.** The `forecast_metrics.json` shipped in earlier versions of
  this repo claimed 12.7% overall MAPE. Re-running the *exact same* Prophet configuration against the *exact
  same* `data/transactions.csv` reproduces **28.3%**, not 12.7% — the checked-in metrics file did not match
  the checked-in data (likely generated against an earlier, less noisy version of `generate_data.py`'s
  synthetic series). The per-category tuning + discount regressor in this version brings that reproducible
  baseline down to **27.2%**, a real but modest improvement — not the dramatic fix the old numbers implied.
  Demand for this synthetic dataset is genuinely noisy; closing the gap to 12% needs either less synthetic
  noise in `generate_data.py` or additional regressors (promotions calendar, holiday effects, price changes)
  beyond what's currently generated.
- **Churn labels are partially confounded by the data generator.** `simulate_churn_cohort()` in
  `generate_data.py` produces churn by truncating transaction history for a sampled cohort of customers
  before the "as of" date. That means `frequency`/`monetary` — the two strongest churn predictors — are
  partly artifacts of how much history was truncated, not purely behavioral signal. This isn't leakage in
  the strict sense (the model can't see the future), but it does mean the reported AUC/recall are likely
  optimistic relative to a real production dataset where churn isn't generated by censoring history the
  same way. Treat these as upper-bound estimates on this synthetic dataset.
- **Churn scores now come from 5-fold out-of-fold prediction** (`score_out_of_fold` in
  `churn_prediction.py`), not the single train/test-split model scoring rows it was trained on. This is
  more honest but also means `churn_scores.csv` and the reported test-set metrics come from slightly
  different models (OOF ensemble vs. single holdout model) — expected in this kind of batch setup, but
  worth knowing if you're trying to reconcile the two exactly.
- **`blend_with_lstm()` is an extension point, not a shipped ensemble.** No LSTM residual model exists in
  this repo. The dashboard and this README describe forecasting as Prophet-based only — please don't
  re-introduce "Prophet+LSTM ensemble" language until an LSTM component actually exists.

## 🗺️ Roadmap / Future Improvements

- Regenerate `data/transactions.csv` with a documented, versioned seed and re-baseline all metrics so the
  numbers in `models/*.json` always match what's reproducible from the checked-in data
- Add a genuine LSTM residual-correction layer to close the gap on Electronics (highest per-category MAPE)
- Add non-generator-confounded churn features (support tickets, engagement events) once real data is available,
  to validate whether the 0.84 AUC holds outside the synthetic censoring setup
- Wire `src/drift_detection.py` into an Airflow DAG for automated retraining triggers
- Kubernetes manifests for production scaling (see `docker/` for the Docker layer; k8s YAML is a natural next step)

## 📂 Repository Structure

```
retailpulse/
├── data/                  # Generated datasets (gitignored in real repos; included here for demo)
├── models/                # Trained model artifacts, metrics, SHAP values, drift reports
├── src/                   # Pipeline source code
│   ├── generate_data.py
│   ├── segmentation.py
│   ├── forecasting.py      # per-category Prophet tuning + discount regressor
│   ├── churn_prediction.py # class-weighted XGBoost, OOF scoring, SHAP explainability
│   ├── inventory_optimization.py
│   ├── drift_detection.py
│   └── run_pipeline.py    # MLflow-tracked orchestrator
├── dashboard/
│   ├── app.py              # Streamlit dashboard (F06)
│   └── theme.py            # Shared design tokens, Plotly theme, icon set (no hardcoded emoji)
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── tests/
│   └── test_pipeline.py
├── .github/workflows/ci-cd.yml
├── requirements.txt
└── README.md
```

## 🔐 Security & Privacy

- No customer PII beyond synthetic demo IDs; in production, anonymize/pseudonymize customer records before storage
- `.gitignore` excludes secrets, `.env` files, and large model binaries
- Recommended for production: role-based dashboard access, JWT-secured API endpoints, audit logging

## 🙏 Personal Reflection

Building RetailPulse end-to-end surfaced a few real lessons: Prophet's multiplicative seasonality mode
fit retail's holiday-driven demand far better than additive; tuning K-Means with a silhouette-score
sweep produced far more interpretable segments than guessing k; and being honest about the churn
model's AUC after removing a leaky feature was more valuable for the portfolio than reporting an
inflated number — production ML is as much about knowing what *not* to trust as it is about model choice.

---
*Zidio Development — Data Science & Analytics Domain — March 2026*
