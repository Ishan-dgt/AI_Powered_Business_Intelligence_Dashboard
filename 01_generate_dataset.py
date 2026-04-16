"""
=============================================================
AI-Powered BI Dashboard — Sample Dataset Generator
=============================================================
Generates a realistic, multi-dimensional sales dataset with:
  • 3 years of daily transactions (2022-2024)
  • Region / Product / Category dimensions
  • Built-in seasonality, trend, and noise
  • Customer-level data for CLV / Churn KPIs
=============================================================
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

np.random.seed(42)

# ── Configuration ────────────────────────────────────────────
START_DATE   = datetime(2022, 1, 1)
END_DATE     = datetime(2024, 12, 31)
N_CUSTOMERS  = 2_000
OUTPUT_DIR   = "data"

REGIONS = {
    "North": 1.10,   # multiplier vs base
    "South": 0.90,
    "East":  1.05,
    "West":  1.15,
    "Central": 0.95,
}

CATEGORIES = {
    "Electronics":  {"base_price": 450, "margin": 0.22, "weight": 0.30},
    "Clothing":     {"base_price":  85, "margin": 0.48, "weight": 0.25},
    "Home & Garden":{"base_price": 120, "margin": 0.35, "weight": 0.20},
    "Sports":       {"base_price": 150, "margin": 0.38, "weight": 0.15},
    "Books":        {"base_price":  25, "margin": 0.40, "weight": 0.10},
}

PRODUCTS = {
    "Electronics":   ["Laptop", "Smartphone", "Tablet", "Headphones", "Smart TV"],
    "Clothing":      ["T-Shirt", "Jeans", "Jacket", "Sneakers", "Dress"],
    "Home & Garden": ["Sofa", "Lamp", "Rug", "Plant Pot", "Kitchen Set"],
    "Sports":        ["Yoga Mat", "Dumbbell Set", "Running Shoes", "Bicycle", "Tennis Racket"],
    "Books":         ["Fiction Novel", "Business Book", "Cookbook", "Textbook", "Self-Help"],
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Helper: seasonal demand multiplier ───────────────────────
def seasonal_multiplier(date: datetime) -> float:
    """Simulate Q4 holiday spike, summer dip, and slight mid-year bump."""
    m = date.month
    if m in [11, 12]:   return np.random.uniform(1.4, 1.8)   # holiday
    if m in [1,  2]:    return np.random.uniform(0.7, 0.9)   # post-holiday lull
    if m in [6,  7]:    return np.random.uniform(0.85, 1.10) # summer
    if m in [8,  9]:    return np.random.uniform(1.0, 1.20)  # back-to-school
    return np.random.uniform(0.95, 1.15)


# ── Helper: year-over-year growth trend ──────────────────────
def growth_trend(date: datetime) -> float:
    years_from_start = (date - START_DATE).days / 365.25
    return 1 + 0.12 * years_from_start   # ~12% annual growth


# ── 1. Sales Transactions Table ──────────────────────────────
print("⏳  Generating sales transactions …")
records = []
date_range = pd.date_range(START_DATE, END_DATE, freq="D")

for date in date_range:
    n_orders = int(np.random.poisson(lam=35) * seasonal_multiplier(date) * growth_trend(date))
    for _ in range(n_orders):
        category   = np.random.choice(
            list(CATEGORIES.keys()),
            p=[v["weight"] for v in CATEGORIES.values()]
        )
        cat_cfg    = CATEGORIES[category]
        product    = np.random.choice(PRODUCTS[category])
        region     = np.random.choice(list(REGIONS.keys()))
        region_mul = REGIONS[region]
        quantity   = np.random.randint(1, 6)
        unit_price = round(
            cat_cfg["base_price"]
            * region_mul
            * np.random.uniform(0.85, 1.15),
            2
        )
        discount   = round(np.random.choice([0, 0, 0, 0.05, 0.10, 0.15],
                                             p=[0.55, 0.15, 0.10, 0.10, 0.07, 0.03]), 2)
        revenue    = round(unit_price * quantity * (1 - discount), 2)
        cogs       = round(revenue * (1 - cat_cfg["margin"]), 2)
        profit     = round(revenue - cogs, 2)
        customer_id = np.random.randint(1, N_CUSTOMERS + 1)

        records.append({
            "order_id":    f"ORD-{date.strftime('%Y%m%d')}-{len(records):06d}",
            "date":        date.date(),
            "year":        date.year,
            "month":       date.month,
            "quarter":     f"Q{(date.month - 1) // 3 + 1}",
            "week":        date.isocalendar()[1],
            "region":      region,
            "category":    category,
            "product":     product,
            "customer_id": f"CUST-{customer_id:05d}",
            "quantity":    quantity,
            "unit_price":  unit_price,
            "discount":    discount,
            "revenue":     revenue,
            "cogs":        cogs,
            "profit":      profit,
        })

sales_df = pd.DataFrame(records)
sales_df.to_csv(f"{OUTPUT_DIR}/sales_transactions.csv", index=False)
print(f"   ✅  {len(sales_df):,} transactions → {OUTPUT_DIR}/sales_transactions.csv")


# ── 2. Customer Table (for CLV / Churn) ──────────────────────
print("⏳  Generating customer table …")
customer_ids = [f"CUST-{i:05d}" for i in range(1, N_CUSTOMERS + 1)]
acquisition_dates = pd.to_datetime(
    np.random.choice(pd.date_range(START_DATE, END_DATE), size=N_CUSTOMERS)
)
segments = np.random.choice(
    ["Premium", "Regular", "Occasional"],
    size=N_CUSTOMERS, p=[0.20, 0.55, 0.25]
)
churn_prob = {"Premium": 0.05, "Regular": 0.18, "Occasional": 0.40}
churned = [np.random.rand() < churn_prob[s] for s in segments]

customers_df = pd.DataFrame({
    "customer_id":       customer_ids,
    "acquisition_date":  acquisition_dates.date,
    "segment":           segments,
    "churned":           churned,
    "marketing_channel": np.random.choice(
        ["Organic", "Paid Search", "Social Media", "Email", "Referral"],
        size=N_CUSTOMERS, p=[0.30, 0.25, 0.20, 0.15, 0.10]
    ),
    "age_group": np.random.choice(
        ["18-24", "25-34", "35-44", "45-54", "55+"],
        size=N_CUSTOMERS, p=[0.15, 0.30, 0.25, 0.20, 0.10]
    ),
})
customers_df.to_csv(f"{OUTPUT_DIR}/customers.csv", index=False)
print(f"   ✅  {len(customers_df):,} customers → {OUTPUT_DIR}/customers.csv")


# ── 3. Marketing Spend Table ──────────────────────────────────
print("⏳  Generating marketing spend …")
months = pd.date_range(START_DATE, END_DATE, freq="MS")
marketing_records = []
for m in months:
    for region in REGIONS:
        base_spend = np.random.uniform(8_000, 25_000)
        # Q4 gets 2x budget
        spend = base_spend * (2.0 if m.month in [10, 11, 12] else 1.0)
        marketing_records.append({
            "month":   m.date(),
            "region":  region,
            "channel": np.random.choice(["Digital", "TV", "Print", "Events"]),
            "spend":   round(spend, 2),
        })
marketing_df = pd.DataFrame(marketing_records)
marketing_df.to_csv(f"{OUTPUT_DIR}/marketing_spend.csv", index=False)
print(f"   ✅  {len(marketing_df):,} rows → {OUTPUT_DIR}/marketing_spend.csv")


# ── 4. Pre-aggregated monthly summary ────────────────────────
print("⏳  Building monthly summary …")
monthly = (
    sales_df
    .groupby(["year", "month", "quarter", "region", "category"])
    .agg(
        total_revenue  = ("revenue",  "sum"),
        total_profit   = ("profit",   "sum"),
        total_cogs     = ("cogs",     "sum"),
        total_orders   = ("order_id", "count"),
        total_quantity = ("quantity", "sum"),
        avg_order_val  = ("revenue",  "mean"),
    )
    .reset_index()
)
monthly["profit_margin_pct"] = (monthly["total_profit"] / monthly["total_revenue"] * 100).round(2)
monthly["date"] = pd.to_datetime(monthly[["year", "month"]].assign(day=1))
monthly.to_csv(f"{OUTPUT_DIR}/monthly_summary.csv", index=False)
print(f"   ✅  {len(monthly):,} rows → {OUTPUT_DIR}/monthly_summary.csv")


print("\n🎉  All datasets generated successfully!")
print(f"   Files saved to: ./{OUTPUT_DIR}/")
