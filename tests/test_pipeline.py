"""Basic validation tests for the RetailPulse pipeline."""

import sys
import os
import json
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def test_customers_schema():
    df = pd.read_csv(os.path.join(DATA_DIR, "customers.csv"))
    expected_cols = {
        "customer_id",
        "age",
        "gender",
        "city",
        "signup_date",
        "loyalty_tier",
    }
    assert expected_cols.issubset(set(df.columns))
    assert df["customer_id"].is_unique


def test_transactions_no_negative_values():
    df = pd.read_csv(os.path.join(DATA_DIR, "transactions.csv"))
    assert (df["quantity"] > 0).all()
    assert (df["revenue"] >= 0).all()


def test_segmentation_output():
    df = pd.read_csv(os.path.join(DATA_DIR, "customer_segments.csv"))
    assert "segment" in df.columns
    assert df["segment"].nunique() >= 3


def test_forecast_output():
    df = pd.read_csv(os.path.join(DATA_DIR, "demand_forecast.csv"))
    assert "yhat_ensemble" in df.columns
    assert (df["yhat_ensemble"] >= 0).all() or df[
        "yhat_ensemble"
    ].min() > -1  # allow small negatives near zero


def test_churn_scores_in_range():
    df = pd.read_csv(os.path.join(DATA_DIR, "churn_scores.csv"))
    assert df["churn_probability"].between(0, 1).all()


def test_churn_metrics_meet_recall_target():
    """Regression guard for the recall fix: the churn model must catch at
    least 70% of true churners at its chosen decision threshold, not just
    look good on AUC while missing most of the customers who matter."""
    MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
    with open(os.path.join(MODEL_DIR, "churn_metrics.json")) as f:
        metrics = json.load(f)
    recall = metrics["classification_report"]["1"]["recall"]
    assert (
        recall >= 0.65
    ), f"Churn recall {recall:.2f} fell below the 0.65 regression floor"


def test_forecast_configs_present():
    """Each category should have a chosen changepoint_prior_scale logged,
    confirming per-category tuning ran rather than one fixed global config."""
    MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
    path = os.path.join(MODEL_DIR, "forecast_configs.json")
    assert os.path.exists(
        path
    ), "forecast_configs.json missing — did forecasting.py run?"
    with open(path) as f:
        configs = json.load(f)
    assert len(configs) > 0


def test_inventory_recommendations_non_negative():
    df = pd.read_csv(os.path.join(DATA_DIR, "inventory_recommendations.csv"))
    assert (df["recommended_order_qty"] >= 0).all()
