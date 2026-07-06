"""
RetailPulse - Inventory Optimization
F05: Recommend reorder quantities using forecasted demand
"""

import pandas as pd
import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

LEAD_TIME_DAYS = 7
SERVICE_LEVEL_Z = 1.65  # ~95% service level


def compute_recommendations(
    products: pd.DataFrame, forecast: pd.DataFrame
) -> pd.DataFrame:
    # Category-level forecast -> approximate per-product share using current stock as a weight proxy
    cat_daily_demand = (
        forecast.groupby("category")["yhat_ensemble"]
        .mean()
        .rename("avg_daily_category_demand")
    )
    cat_std = (
        forecast.groupby("category")["yhat_ensemble"]
        .std()
        .fillna(0)
        .rename("daily_demand_std")
    )

    products = products.merge(cat_daily_demand, on="category", how="left")
    products = products.merge(cat_std, on="category", how="left")

    n_products_per_cat = products.groupby("category")["product_id"].transform("count")
    products["est_daily_demand"] = (
        products["avg_daily_category_demand"] / n_products_per_cat
    ).round(2)
    products["demand_std"] = (
        products["daily_demand_std"] / np.sqrt(n_products_per_cat)
    ).round(2)

    products["safety_stock"] = (
        SERVICE_LEVEL_Z * products["demand_std"] * np.sqrt(LEAD_TIME_DAYS)
    ).round(0)
    products["reorder_point_calc"] = (
        products["est_daily_demand"] * LEAD_TIME_DAYS + products["safety_stock"]
    ).round(0)

    products["projected_30d_demand"] = (products["est_daily_demand"] * 30).round(0)
    products["recommended_order_qty"] = np.where(
        products["current_stock"] < products["reorder_point_calc"],
        (
            products["projected_30d_demand"]
            + products["safety_stock"]
            - products["current_stock"]
        ).clip(lower=0),
        0,
    ).round(0)

    products["stock_status"] = np.select(
        [
            products["current_stock"] < products["safety_stock"],
            products["current_stock"] < products["reorder_point_calc"],
            products["current_stock"] > products["projected_30d_demand"] * 2,
        ],
        ["Critical - Reorder Now", "Low - Reorder Soon", "Overstocked"],
        default="Healthy",
    )

    cols = [
        "product_id",
        "product_name",
        "category",
        "current_stock",
        "est_daily_demand",
        "safety_stock",
        "reorder_point_calc",
        "projected_30d_demand",
        "recommended_order_qty",
        "stock_status",
        "unit_cost",
        "unit_price",
    ]
    return products[cols]


def main():
    products = pd.read_csv(os.path.join(DATA_DIR, "products.csv"))
    forecast = pd.read_csv(os.path.join(DATA_DIR, "demand_forecast.csv"))
    recs = compute_recommendations(products, forecast)
    recs.to_csv(os.path.join(DATA_DIR, "inventory_recommendations.csv"), index=False)
    print(recs["stock_status"].value_counts())
    print(
        f"Total recommended reorder units: {recs['recommended_order_qty'].sum():,.0f}"
    )


if __name__ == "__main__":
    main()
