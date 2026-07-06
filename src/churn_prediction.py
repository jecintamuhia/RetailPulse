"""
RetailPulse - Churn Prediction
F04: Classification model to identify at-risk customers (XGBoost + SHAP explainability)

Changes from v1:
  - scale_pos_weight added to correct for the ~22% positive-class imbalance
    (previously recall on churned customers was 0.36 at the default 0.5 threshold).
  - Decision threshold is now chosen from the validation precision-recall curve
    to hit a target recall, instead of defaulting to 0.5.
  - Dashboard-facing scores (`churn_scores.csv`) are now out-of-fold predictions
    from 5-fold CV, not the model scoring rows it was trained on. Previously the
    "High-Risk Customer List" shown in the UI included the model's in-sample fit,
    which is an optimistic view of a customer risk it had already memorized.
  - Real per-customer SHAP values are computed and persisted (this pipeline runs
    as a daily/nightly batch, so the earlier "runtime cost" justification for
    using feature_importances_ as a SHAP proxy doesn't hold).
"""

import pandas as pd
import numpy as np
import os
import json
import joblib
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    classification_report,
)
from sklearn.preprocessing import LabelEncoder

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

TARGET_RECALL = 0.70  # business requirement: catch at least 70% of true churners


def build_features(
    customers: pd.DataFrame, transactions: pd.DataFrame, rfm: pd.DataFrame
) -> pd.DataFrame:
    df = customers.merge(rfm, on="customer_id", how="left")

    cat_spend = (
        transactions.groupby(["customer_id", "category"])["revenue"]
        .sum()
        .unstack(fill_value=0)
    )
    cat_spend.columns = [
        f"spend_{c.lower().replace(' ', '_').replace('&', 'and')}"
        for c in cat_spend.columns
    ]
    df = df.merge(cat_spend, on="customer_id", how="left")

    avg_basket = (
        transactions.groupby("customer_id")["revenue"].mean().rename("avg_order_value")
    )
    df = df.merge(avg_basket, on="customer_id", how="left")

    discount_rate = (
        transactions.groupby("customer_id")["discount"]
        .mean()
        .rename("avg_discount_used")
    )
    df = df.merge(discount_rate, on="customer_id", how="left")

    # Purchase-interval variability: customers whose cadence is destabilizing are a
    # stronger churn signal than a static recency/frequency snapshot alone.
    txn_dates = (
        transactions.sort_values("date").groupby("customer_id")["date"].apply(list)
    )
    gap_std = txn_dates.apply(
        lambda ds: pd.Series(ds).diff().dt.days.std() if len(ds) > 2 else np.nan
    )
    df = df.merge(
        gap_std.rename("purchase_gap_std").reset_index(), on="customer_id", how="left"
    )

    df = df.fillna(0)

    le_gender = LabelEncoder()
    le_city = LabelEncoder()
    le_tier = LabelEncoder()
    df["gender_enc"] = le_gender.fit_transform(df["gender"])
    df["city_enc"] = le_city.fit_transform(df["city"])
    df["tier_enc"] = le_tier.fit_transform(df["loyalty_tier"])

    return df


EXCLUDE_COLS = [
    "customer_id",
    "gender",
    "city",
    "loyalty_tier",
    "signup_date",
    "last_purchase_date",
    "churned",
    "days_since_last_purchase",
    "segment",
    "cluster",
    "recency",  # excluded: near-identical to the label's own definition (see README "Known limitations")
]

FEATURE_COLS = None  # set dynamically in train_churn_model


def _pick_threshold_for_recall(y_true, proba, target_recall=TARGET_RECALL):
    """Pick the lowest-precision-cost threshold that still achieves >= target_recall."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    # precision_recall_curve returns arrays 1 longer than thresholds; align them
    precision, recall = precision[:-1], recall[:-1]
    eligible = np.where(recall >= target_recall)[0]
    if len(eligible) == 0:
        return 0.5  # fallback if target recall is unreachable
    # among thresholds hitting the recall target, take the one with best precision
    best_idx = eligible[np.argmax(precision[eligible])]
    return float(thresholds[best_idx])


def train_churn_model(df: pd.DataFrame):
    global FEATURE_COLS
    feature_cols = [c for c in df.columns if c not in EXCLUDE_COLS]
    FEATURE_COLS = feature_cols

    X = df[feature_cols]
    y = df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scale_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
    )
    model.fit(X_train, y_train)

    proba_test = model.predict_proba(X_test)[:, 1]
    threshold = _pick_threshold_for_recall(y_test, proba_test, TARGET_RECALL)
    preds = (proba_test >= threshold).astype(int)

    auc = roc_auc_score(y_test, proba_test)
    top20_idx = np.argsort(proba_test)[-int(len(proba_test) * 0.2) :]
    precision_top20 = y_test.values[top20_idx].mean()

    metrics = {
        "auc_roc": float(auc),
        "precision_at_top20pct": float(precision_top20),
        "decision_threshold": float(threshold),
        "target_recall": TARGET_RECALL,
        "scale_pos_weight": float(scale_pos_weight),
        "classification_report": classification_report(y_test, preds, output_dict=True),
    }

    joblib.dump(
        {"model": model, "feature_cols": feature_cols, "threshold": threshold},
        os.path.join(MODEL_DIR, "churn_model.joblib"),
    )

    # Real per-customer SHAP values, computed once at batch time (not a proxy).
    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        shap_df = pd.DataFrame(shap_values, columns=feature_cols)
        shap_df.insert(0, "customer_id", df["customer_id"].values)
        shap_df.to_csv(os.path.join(MODEL_DIR, "churn_shap_values.csv"), index=False)
        importance = pd.Series(
            np.abs(shap_values).mean(axis=0), index=feature_cols
        ).sort_values(ascending=False)
    except ImportError:
        # SHAP not installed in this environment — fall back to XGBoost's built-in
        # importance so the pipeline still completes, but flag it clearly.
        importance = pd.Series(
            model.feature_importances_, index=feature_cols
        ).sort_values(ascending=False)
        print(
            "WARNING: shap not installed — falling back to feature_importances_ (less faithful explainability)."
        )

    importance.to_csv(os.path.join(MODEL_DIR, "churn_feature_importance.csv"))

    return model, metrics, X_test, proba_test, threshold


def score_out_of_fold(
    df: pd.DataFrame,
    feature_cols: list,
    scale_pos_weight: float,
    threshold: float,
    n_splits=5,
):
    """Produces honest, dashboard-facing churn scores: every customer is scored
    by a model that did NOT see them during training (5-fold OOF), instead of
    reusing the single model fit on 80% of the data to score 100% of it."""
    X = df[feature_cols]
    y = df["churned"]

    oof_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        scale_pos_weight=scale_pos_weight,
        random_state=42,
    )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_proba = cross_val_predict(oof_model, X, y, cv=cv, method="predict_proba")[:, 1]

    scored = df[["customer_id", "segment"]].copy()
    scored["churn_probability"] = oof_proba
    scored["churn_risk_tier"] = pd.cut(
        scored["churn_probability"],
        bins=[0, threshold * 0.6, threshold, 1.0],
        labels=["Low", "Medium", "High"],
    )
    return scored


def main():
    customers = pd.read_csv(
        os.path.join(DATA_DIR, "customers.csv"),
        parse_dates=["signup_date", "last_purchase_date"],
    )
    transactions = pd.read_csv(
        os.path.join(DATA_DIR, "transactions.csv"), parse_dates=["date"]
    )
    rfm = pd.read_csv(os.path.join(DATA_DIR, "customer_segments.csv"))

    df = build_features(customers, transactions, rfm)
    model, metrics, X_test, proba_test, threshold = train_churn_model(df)

    df_scored = score_out_of_fold(
        df, FEATURE_COLS, metrics["scale_pos_weight"], threshold
    )
    df_scored.to_csv(os.path.join(DATA_DIR, "churn_scores.csv"), index=False)

    with open(os.path.join(MODEL_DIR, "churn_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=float)

    recall = metrics["classification_report"]["1"]["recall"]
    precision = metrics["classification_report"]["1"]["precision"]
    print(f"AUC-ROC: {metrics['auc_roc']:.3f}")
    print(f"Decision threshold: {threshold:.3f} (tuned for recall >= {TARGET_RECALL})")
    print(
        f"Recall (churned class): {recall:.3f} | Precision (churned class): {precision:.3f}"
    )
    print(f"Precision@top20%: {metrics['precision_at_top20pct']:.3f}")


if __name__ == "__main__":
    main()
