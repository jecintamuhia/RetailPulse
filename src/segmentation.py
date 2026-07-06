"""
RetailPulse - Customer Segmentation (RFM + K-Means)
F02: 6-8 meaningful segments with business interpretation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import os
import joblib

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

SEGMENT_LABELS = {
    0: "Champions",
    1: "Loyal Customers",
    2: "At Risk",
    3: "New Customers",
    4: "Big Spenders",
    5: "Hibernating",
    6: "Promising",
    7: "Lost",
}


def compute_rfm(transactions: pd.DataFrame, as_of=None) -> pd.DataFrame:
    if as_of is None:
        as_of = transactions["date"].max()
    else:
        as_of = pd.to_datetime(as_of)

    grouped = (
        transactions.groupby("customer_id")
        .agg(
            last_purchase=("date", "max"),
            frequency=("transaction_id", "nunique"),
            monetary=("revenue", "sum"),
        )
        .reset_index()
    )
    grouped["recency"] = (as_of - grouped["last_purchase"]).dt.days
    return grouped[["customer_id", "recency", "frequency", "monetary"]]


def fit_segments(rfm: pd.DataFrame, n_clusters=6, random_state=42):
    features = rfm[["recency", "frequency", "monetary"]].copy()
    # log-transform monetary/frequency to reduce skew
    features["monetary"] = np.log1p(features["monetary"])
    features["frequency"] = np.log1p(features["frequency"])

    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    best_k, best_score, best_model = n_clusters, -1, None
    # quick search across plausible k if not fixed
    for k in range(4, 9):
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(scaled)
        score = silhouette_score(scaled, labels)
        if score > best_score:
            best_k, best_score, best_model = k, score, km

    rfm = rfm.copy()
    rfm["cluster"] = best_model.predict(scaled)

    # Rank clusters by an RFM composite score (higher = better customer) to assign business labels
    cluster_profile = rfm.groupby("cluster").agg(
        recency=("recency", "mean"),
        frequency=("frequency", "mean"),
        monetary=("monetary", "mean"),
    )
    cluster_profile["score"] = (
        -cluster_profile["recency"].rank()
        + cluster_profile["frequency"].rank()
        + cluster_profile["monetary"].rank()
    )
    ranked = cluster_profile.sort_values("score", ascending=False).index.tolist()
    label_map = {
        cluster_id: SEGMENT_LABELS.get(rank, f"Segment {rank}")
        for rank, cluster_id in enumerate(ranked)
    }
    rfm["segment"] = rfm["cluster"].map(label_map)

    joblib.dump(
        {
            "scaler": scaler,
            "model": best_model,
            "label_map": label_map,
            "k": best_k,
            "silhouette": best_score,
        },
        os.path.join(MODEL_DIR, "segmentation_model.joblib"),
    )

    return rfm, best_k, best_score


def main():
    transactions = pd.read_csv(
        os.path.join(DATA_DIR, "transactions.csv"), parse_dates=["date"]
    )
    rfm = compute_rfm(transactions)
    rfm, k, score = fit_segments(rfm)
    rfm.to_csv(os.path.join(DATA_DIR, "customer_segments.csv"), index=False)
    print(f"Fitted {k} segments (silhouette={score:.3f})")
    print(rfm["segment"].value_counts())


if __name__ == "__main__":
    main()
