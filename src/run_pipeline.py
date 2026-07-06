"""
RetailPulse - MLflow-tracked Pipeline Runner
Runs the full pipeline (segmentation -> forecasting -> churn -> inventory)
and logs parameters, metrics, and artifacts to MLflow for reproducibility.
"""

import mlflow
import pandas as pd
import os
import time

from segmentation import compute_rfm, fit_segments
from forecasting import run_all_forecasts, blend_with_lstm
from churn_prediction import build_features, train_churn_model, score_out_of_fold
from inventory_optimization import compute_recommendations

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

mlflow.set_tracking_uri(
    os.environ.get(
        "MLFLOW_TRACKING_URI",
        f"sqlite:///{os.path.join(os.path.dirname(__file__), '..', 'mlflow.db')}",
    )
)
mlflow.set_experiment("retailpulse-daily-batch")


def main():
    with mlflow.start_run(run_name=f"batch-{time.strftime('%Y%m%d-%H%M%S')}"):
        t0 = time.time()

        customers = pd.read_csv(
            os.path.join(DATA_DIR, "customers.csv"),
            parse_dates=["signup_date", "last_purchase_date"],
        )
        transactions = pd.read_csv(
            os.path.join(DATA_DIR, "transactions.csv"), parse_dates=["date"]
        )
        products = pd.read_csv(os.path.join(DATA_DIR, "products.csv"))

        mlflow.log_param("n_customers", len(customers))
        mlflow.log_param("n_products", len(products))
        mlflow.log_param("n_transactions", len(transactions))

        # 1. Segmentation
        rfm = compute_rfm(transactions)
        rfm, k, silhouette = fit_segments(rfm)
        rfm.to_csv(os.path.join(DATA_DIR, "customer_segments.csv"), index=False)
        mlflow.log_metric("segmentation_k", k)
        mlflow.log_metric("segmentation_silhouette", silhouette)

        # 2. Forecasting
        forecasts, fc_metrics = run_all_forecasts(transactions, horizon=30)
        forecasts = blend_with_lstm(forecasts)
        forecasts.to_csv(os.path.join(DATA_DIR, "demand_forecast.csv"), index=False)
        mlflow.log_metric("forecast_overall_mape", fc_metrics.get("overall_mape", -1))
        for cat, m in fc_metrics.items():
            if cat != "overall_mape" and m is not None:
                mlflow.log_metric(
                    f"mape_{cat.lower().replace(' ', '_').replace('&', 'and')}", m
                )

        # 3. Churn
        df = build_features(customers, transactions, rfm)
        model, churn_metrics, _, _, threshold = train_churn_model(df)
        mlflow.log_metric("churn_auc_roc", churn_metrics["auc_roc"])
        mlflow.log_metric(
            "churn_precision_top20", churn_metrics["precision_at_top20pct"]
        )
        mlflow.log_metric(
            "churn_recall", churn_metrics["classification_report"]["1"]["recall"]
        )
        mlflow.log_metric("churn_decision_threshold", threshold)

        # Out-of-fold scores are what the dashboard displays — never the
        # single holdout model scoring rows it was trained on.
        from churn_prediction import FEATURE_COLS

        churn_scores = score_out_of_fold(
            df, FEATURE_COLS, churn_metrics["scale_pos_weight"], threshold
        )
        churn_scores.to_csv(os.path.join(DATA_DIR, "churn_scores.csv"), index=False)
        mlflow.log_artifact(os.path.join(DATA_DIR, "churn_scores.csv"))

        # 4. Inventory
        recs = compute_recommendations(
            products, forecasts.rename(columns={"yhat_ensemble": "yhat_ensemble"})
        )
        recs.to_csv(
            os.path.join(DATA_DIR, "inventory_recommendations.csv"), index=False
        )
        mlflow.log_metric(
            "total_reorder_units", float(recs["recommended_order_qty"].sum())
        )
        mlflow.log_metric(
            "critical_stock_skus",
            int((recs["stock_status"] == "Critical - Reorder Now").sum()),
        )

        runtime = time.time() - t0
        mlflow.log_metric("pipeline_runtime_seconds", runtime)

        mlflow.log_artifact(os.path.join(DATA_DIR, "customer_segments.csv"))
        mlflow.log_artifact(os.path.join(DATA_DIR, "demand_forecast.csv"))
        mlflow.log_artifact(os.path.join(DATA_DIR, "inventory_recommendations.csv"))

        print(f"Pipeline complete in {runtime:.1f}s (target < 300s)")
        print(
            f"MAPE: {fc_metrics.get('overall_mape'):.2f}% | Churn AUC: {churn_metrics['auc_roc']:.3f}"
        )


if __name__ == "__main__":
    main()
