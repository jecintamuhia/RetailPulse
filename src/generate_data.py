"""
RetailPulse - Synthetic Retail Dataset Generator
Generates realistic sales, customer, and inventory data for the platform.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

np.random.seed(42)

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

N_CUSTOMERS = 2000
N_PRODUCTS = 60
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2026, 6, 1)
CATEGORIES = ["Grocery", "Electronics", "Apparel", "Home & Kitchen", "Beauty", "Sports"]


def generate_customers(n=N_CUSTOMERS):
    cities = [
        "Bengaluru",
        "Mumbai",
        "Delhi",
        "Hyderabad",
        "Chennai",
        "Pune",
        "Kolkata",
        "Ahmedabad",
    ]
    signup_dates = pd.to_datetime(
        np.random.randint(
            START_DATE.toordinal(), (START_DATE + timedelta(days=400)).toordinal(), n
        ),
        unit="D",
        origin="unix",
    )
    df = pd.DataFrame(
        {
            "customer_id": [f"CUST{str(i).zfill(5)}" for i in range(n)],
            "age": np.random.randint(18, 70, n),
            "gender": np.random.choice(["M", "F", "Other"], n, p=[0.48, 0.48, 0.04]),
            "city": np.random.choice(cities, n),
            "signup_date": signup_dates,
            "loyalty_tier": np.random.choice(
                ["Bronze", "Silver", "Gold", "Platinum"], n, p=[0.4, 0.3, 0.2, 0.1]
            ),
        }
    )
    return df


def generate_products(n=N_PRODUCTS):
    rows = []
    for i in range(n):
        cat = np.random.choice(CATEGORIES)
        base_price = round(np.random.uniform(5, 500), 2)
        rows.append(
            {
                "product_id": f"PROD{str(i).zfill(4)}",
                "product_name": f"{cat} Item {i}",
                "category": cat,
                "unit_price": base_price,
                "unit_cost": round(base_price * np.random.uniform(0.5, 0.75), 2),
                "current_stock": np.random.randint(20, 500),
                "reorder_point": np.random.randint(10, 50),
            }
        )
    return pd.DataFrame(rows)


def generate_transactions(customers, products, start=START_DATE, end=END_DATE):
    days = (end - start).days
    rows = []
    txn_id = 0
    # base daily demand per product with seasonality + trend + noise
    for d in range(days):
        date = start + timedelta(days=d)
        dow_factor = 1.3 if date.weekday() >= 5 else 1.0
        month_factor = 1.0 + 0.25 * np.sin(2 * np.pi * date.month / 12)
        trend_factor = 1.0 + 0.0003 * d  # slow upward trend
        n_txns_today = int(
            np.random.poisson(120) * dow_factor * month_factor * trend_factor
        )
        cust_sample = customers.sample(min(n_txns_today, len(customers)), replace=True)
        for _, cust in cust_sample.iterrows():
            n_items = np.random.randint(1, 5)
            prods = products.sample(n_items)
            for _, prod in prods.iterrows():
                qty = np.random.randint(1, 6)
                discount = np.random.choice(
                    [0, 0.05, 0.10, 0.15], p=[0.6, 0.2, 0.15, 0.05]
                )
                price = prod["unit_price"] * (1 - discount)
                rows.append(
                    {
                        "transaction_id": f"TXN{str(txn_id).zfill(7)}",
                        "date": date,
                        "customer_id": cust["customer_id"],
                        "product_id": prod["product_id"],
                        "category": prod["category"],
                        "quantity": qty,
                        "unit_price": prod["unit_price"],
                        "discount": discount,
                        "revenue": round(price * qty, 2),
                    }
                )
                txn_id += 1
    return pd.DataFrame(rows)


def simulate_churn_cohort(
    transactions, customers, churn_fraction=0.22, as_of=END_DATE, min_silence_days=100
):
    """Pick a subset of customers and truncate their transaction history so they
    appear genuinely inactive as of `as_of`, producing a realistic churn signal."""
    churn_customers = customers.sample(frac=churn_fraction, random_state=7)[
        "customer_id"
    ]
    cutoff = as_of - timedelta(days=min_silence_days)
    mask_to_drop = transactions["customer_id"].isin(churn_customers) & (
        transactions["date"] > cutoff
    )
    transactions = transactions[~mask_to_drop].reset_index(drop=True)
    return transactions


def inject_churn_labels(customers, transactions, as_of=END_DATE):
    last_purchase = transactions.groupby("customer_id")["date"].max().reset_index()
    last_purchase.columns = ["customer_id", "last_purchase_date"]
    customers = customers.merge(last_purchase, on="customer_id", how="left")
    customers["last_purchase_date"] = customers["last_purchase_date"].fillna(
        customers["signup_date"]
    )
    customers["days_since_last_purchase"] = (
        as_of - customers["last_purchase_date"]
    ).dt.days
    customers["churned"] = (customers["days_since_last_purchase"] > 90).astype(int)
    return customers


def main():
    print("Generating customers...")
    customers = generate_customers()
    print("Generating products...")
    products = generate_products()
    print("Generating transactions (this may take a minute)...")
    transactions = generate_transactions(customers, products)
    print(f"Generated {len(transactions):,} transactions")

    transactions = simulate_churn_cohort(transactions, customers)
    customers = inject_churn_labels(customers, transactions)

    customers.to_csv(os.path.join(OUT_DIR, "customers.csv"), index=False)
    products.to_csv(os.path.join(OUT_DIR, "products.csv"), index=False)
    transactions.to_csv(os.path.join(OUT_DIR, "transactions.csv"), index=False)
    print("Saved customers.csv, products.csv, transactions.csv to /data")


if __name__ == "__main__":
    main()
