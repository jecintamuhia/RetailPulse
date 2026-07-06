"""
RetailPulse - Drift Detection
Compares a recent "current" window of transactions/customer features against a
reference window to detect data drift, supporting the automated retraining loop.
"""

import pandas as pd
import os
import json

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def simple_psi(reference: pd.Series, current: pd.Series, bins=10) -> float:
    """Population Stability Index — lightweight drift metric that doesn't require
    the full Evidently AI report generation (useful for fast daily batch checks).
    PSI < 0.1: no drift, 0.1-0.25: moderate drift, > 0.25: significant drift."""
    import numpy as np

    quantiles = pd.qcut(reference, q=bins, duplicates="drop", retbins=True)[1]
    quantiles[0], quantiles[-1] = -np.inf, np.inf

    ref_counts = pd.cut(reference, bins=quantiles).value_counts(sort=False)
    cur_counts = pd.cut(current, bins=quantiles).value_counts(sort=False)

    ref_pct = (ref_counts / len(reference)).clip(lower=1e-4)
    cur_pct = (cur_counts / len(current)).clip(lower=1e-4)

    psi = float(((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)).sum())
    return psi


def run_drift_check():
    transactions = pd.read_csv(
        os.path.join(DATA_DIR, "transactions.csv"), parse_dates=["date"]
    )
    cutoff = transactions["date"].max() - pd.Timedelta(days=30)
    reference = transactions[transactions["date"] < cutoff]
    current = transactions[transactions["date"] >= cutoff]

    report = {}
    for col in ["revenue", "quantity", "discount"]:
        try:
            psi = simple_psi(reference[col], current[col])
            report[col] = {
                "psi": round(psi, 4),
                "drift_detected": psi > 0.25,
                "severity": (
                    "significant"
                    if psi > 0.25
                    else ("moderate" if psi > 0.1 else "none")
                ),
            }
        except Exception as e:
            report[col] = {"error": str(e)}

    with open(os.path.join(MODEL_DIR, "drift_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    any_drift = any(
        v.get("drift_detected") for v in report.values() if isinstance(v, dict)
    )
    if any_drift:
        print("⚠️  Drift detected — recommend triggering retraining pipeline.")
    else:
        print("✅ No significant drift detected.")
    return report


if __name__ == "__main__":
    run_drift_check()
