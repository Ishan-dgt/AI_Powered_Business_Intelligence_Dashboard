"""
=============================================================
AI-Powered BI Dashboard — KPI Engine & Feature Engineering
=============================================================
Computes all dashboard KPIs:
  • Revenue Growth Rate (MoM, YoY)
  • Profit Margin
  • Customer Lifetime Value (CLV)
  • Customer Churn Rate
  • Moving Averages (7d, 30d, 90d)
  • Seasonality Index
  • Segment Performance Score
=============================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR   = Path("data")
OUTPUT_DIR = Path("data/processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Load raw data ─────────────────────────────────────────────
print("📂  Loading datasets …")
sales      = pd.read_csv(DATA_DIR / "sales_transactions.csv", parse_dates=["date"])
customers  = pd.read_csv(DATA_DIR / "customers.csv",          parse_dates=["acquisition_date"])
marketing  = pd.read_csv(DATA_DIR / "marketing_spend.csv",    parse_dates=["month"])
monthly    = pd.read_csv(DATA_DIR / "monthly_summary.csv",    parse_dates=["date"])


# ════════════════════════════════════════════════════════════
# 1.  DAILY KPI SERIES (for trend charts)
# ════════════════════════════════════════════════════════════
print("⚙️   Computing daily KPIs …")

daily = (
    sales
    .groupby("date")
    .agg(
        revenue  = ("revenue",  "sum"),
        profit   = ("profit",   "sum"),
        orders   = ("order_id", "count"),
        qty      = ("quantity", "sum"),
        customers_active = ("customer_id", "nunique"),
    )
    .reset_index()
    .sort_values("date")
)

# Moving averages
for window in [7, 30, 90]:
    daily[f"revenue_ma{window}"]  = daily["revenue"].rolling(window, min_periods=1).mean().round(2)
    daily[f"profit_ma{window}"]   = daily["profit"].rolling(window, min_periods=1).mean().round(2)

# Day-over-day growth
daily["revenue_dod_pct"] = daily["revenue"].pct_change().mul(100).round(2)

# Profit margin
daily["profit_margin_pct"] = (daily["profit"] / daily["revenue"] * 100).round(2)

# Seasonality index (actual / rolling 90d mean)
daily["seasonality_idx"] = (daily["revenue"] / daily["revenue_ma90"]).round(3)

daily.to_csv(OUTPUT_DIR / "daily_kpis.csv", index=False)
print(f"   ✅  daily_kpis.csv  ({len(daily)} rows)")


# ════════════════════════════════════════════════════════════
# 2.  MONTHLY KPI SERIES
# ════════════════════════════════════════════════════════════
print("⚙️   Computing monthly KPIs …")

monthly_agg = (
    sales
    .assign(period=lambda d: d["date"].dt.to_period("M"))
    .groupby("period")
    .agg(
        revenue     = ("revenue",     "sum"),
        profit      = ("profit",      "sum"),
        cogs        = ("cogs",        "sum"),
        orders      = ("order_id",    "count"),
        customers   = ("customer_id", "nunique"),
    )
    .reset_index()
)
monthly_agg["date"]              = monthly_agg["period"].dt.to_timestamp()
monthly_agg["profit_margin_pct"] = (monthly_agg["profit"] / monthly_agg["revenue"] * 100).round(2)
monthly_agg["revenue_mom_pct"]   = monthly_agg["revenue"].pct_change().mul(100).round(2)
monthly_agg["revenue_yoy_pct"]   = monthly_agg["revenue"].pct_change(12).mul(100).round(2)
monthly_agg["avg_order_value"]   = (monthly_agg["revenue"] / monthly_agg["orders"]).round(2)
monthly_agg["revenue_ma3"]       = monthly_agg["revenue"].rolling(3, min_periods=1).mean().round(2)
monthly_agg["revenue_ma6"]       = monthly_agg["revenue"].rolling(6, min_periods=1).mean().round(2)

monthly_agg.drop(columns=["period"]).to_csv(OUTPUT_DIR / "monthly_kpis.csv", index=False)
print(f"   ✅  monthly_kpis.csv  ({len(monthly_agg)} rows)")


# ════════════════════════════════════════════════════════════
# 3.  CUSTOMER LIFETIME VALUE (CLV)
# ════════════════════════════════════════════════════════════
print("⚙️   Computing CLV …")

# Revenue per customer
cust_revenue = (
    sales
    .groupby("customer_id")
    .agg(
        total_revenue   = ("revenue",  "sum"),
        total_orders    = ("order_id", "count"),
        first_purchase  = ("date",     "min"),
        last_purchase   = ("date",     "max"),
    )
    .reset_index()
)
cust_revenue["tenure_days"] = (
    (cust_revenue["last_purchase"] - cust_revenue["first_purchase"]).dt.days + 1
)
cust_revenue["avg_order_value"]    = (cust_revenue["total_revenue"] / cust_revenue["total_orders"]).round(2)
cust_revenue["purchase_frequency"] = (cust_revenue["total_orders"] / (cust_revenue["tenure_days"] / 30)).round(4)

# Merge with customer segment
cust_full = cust_revenue.merge(customers[["customer_id","segment","churned","marketing_channel","age_group"]], on="customer_id", how="left")

# Simple CLV: AOV × Purchase Freq × Expected Lifespan (months)
lifespan_map = {"Premium": 36, "Regular": 18, "Occasional": 9}
cust_full["expected_lifespan_mo"] = cust_full["segment"].map(lifespan_map)
cust_full["clv"] = (
    cust_full["avg_order_value"]
    * cust_full["purchase_frequency"]
    * cust_full["expected_lifespan_mo"]
).round(2)

cust_full.to_csv(OUTPUT_DIR / "customer_clv.csv", index=False)
print(f"   ✅  customer_clv.csv  ({len(cust_full)} rows)")


# ════════════════════════════════════════════════════════════
# 4.  CHURN METRICS
# ════════════════════════════════════════════════════════════
print("⚙️   Computing churn metrics …")

churn_by_segment = (
    cust_full
    .groupby("segment")
    .agg(
        total_customers = ("customer_id",  "count"),
        churned_count   = ("churned",      "sum"),
    )
    .reset_index()
)
churn_by_segment["churn_rate_pct"]    = (churn_by_segment["churned_count"] / churn_by_segment["total_customers"] * 100).round(2)
churn_by_segment["retention_rate_pct"] = (100 - churn_by_segment["churn_rate_pct"]).round(2)
churn_by_segment["avg_clv"] = churn_by_segment["segment"].map(
    cust_full.groupby("segment")["clv"].mean().round(2).to_dict()
)

churn_by_segment.to_csv(OUTPUT_DIR / "churn_metrics.csv", index=False)
print(f"   ✅  churn_metrics.csv  ({len(churn_by_segment)} rows)")


# ════════════════════════════════════════════════════════════
# 5.  REGION & PRODUCT PERFORMANCE SCORECARD
# ════════════════════════════════════════════════════════════
print("⚙️   Computing scorecards …")

region_scorecard = (
    sales
    .groupby(["region", "category"])
    .agg(
        revenue        = ("revenue",   "sum"),
        profit         = ("profit",    "sum"),
        orders         = ("order_id",  "count"),
        avg_discount   = ("discount",  "mean"),
    )
    .reset_index()
)
region_scorecard["margin_pct"]         = (region_scorecard["profit"] / region_scorecard["revenue"] * 100).round(2)
region_scorecard["revenue_share_pct"]  = (region_scorecard["revenue"] / region_scorecard["revenue"].sum() * 100).round(2)

# Performance score (0-100): normalized revenue × margin
r_min, r_max = region_scorecard["revenue"].min(), region_scorecard["revenue"].max()
m_min, m_max = region_scorecard["margin_pct"].min(), region_scorecard["margin_pct"].max()
region_scorecard["perf_score"] = (
    0.6 * (region_scorecard["revenue"]    - r_min) / (r_max - r_min)
  + 0.4 * (region_scorecard["margin_pct"] - m_min) / (m_max - m_min)
) * 100
region_scorecard["perf_score"] = region_scorecard["perf_score"].round(1)

region_scorecard.to_csv(OUTPUT_DIR / "region_scorecard.csv", index=False)
print(f"   ✅  region_scorecard.csv  ({len(region_scorecard)} rows)")


# ════════════════════════════════════════════════════════════
# 6.  ML-READY FEATURE TABLE (for forecasting)
# ════════════════════════════════════════════════════════════
print("⚙️   Building ML feature table …")

features = daily[["date","revenue","profit","orders"]].copy()
features["month"]       = features["date"].dt.month
features["quarter"]     = features["date"].dt.quarter
features["dayofweek"]   = features["date"].dt.dayofweek
features["dayofyear"]   = features["date"].dt.dayofyear
features["weekofyear"]  = features["date"].dt.isocalendar().week.astype(int)
features["year"]        = features["date"].dt.year
features["is_weekend"]  = (features["dayofweek"] >= 5).astype(int)
features["is_q4"]       = (features["month"] >= 10).astype(int)

# Lag features
for lag in [1, 7, 14, 30]:
    features[f"revenue_lag{lag}"] = features["revenue"].shift(lag)

# Rolling statistics
features["revenue_roll7_std"]  = features["revenue"].rolling(7).std().round(2)
features["revenue_roll30_std"] = features["revenue"].rolling(30).std().round(2)

features.dropna().to_csv(OUTPUT_DIR / "ml_features.csv", index=False)
print(f"   ✅  ml_features.csv  ({len(features.dropna())} rows)")


# ════════════════════════════════════════════════════════════
# 7.  SUMMARY KPI SNAPSHOT (for dashboard header tiles)
# ════════════════════════════════════════════════════════════
print("⚙️   Computing KPI snapshot …")

latest_year  = sales["date"].dt.year.max()
prev_year    = latest_year - 1

cur  = sales[sales["date"].dt.year == latest_year]
prev = sales[sales["date"].dt.year == prev_year]

def pct_change(new, old):
    return round((new - old) / old * 100, 2) if old else 0.0

kpi_snapshot = {
    "total_revenue_ytd":       round(cur["revenue"].sum(),  2),
    "total_profit_ytd":        round(cur["profit"].sum(),   2),
    "total_orders_ytd":        int(cur["order_id"].count()),
    "unique_customers_ytd":    int(cur["customer_id"].nunique()),
    "avg_order_value_ytd":     round(cur["revenue"].mean(), 2),
    "profit_margin_pct_ytd":   round(cur["profit"].sum() / cur["revenue"].sum() * 100, 2),
    "revenue_yoy_growth_pct":  pct_change(cur["revenue"].sum(), prev["revenue"].sum()),
    "orders_yoy_growth_pct":   pct_change(cur["order_id"].count(), prev["order_id"].count()),
    "overall_churn_rate_pct":  round(customers["churned"].mean() * 100, 2),
    "avg_clv":                 round(cust_full["clv"].mean(), 2),
}

kpi_df = pd.DataFrame([kpi_snapshot]).T.reset_index()
kpi_df.columns = ["kpi_name", "kpi_value"]
kpi_df.to_csv(OUTPUT_DIR / "kpi_snapshot.csv", index=False)

print(f"\n{'─'*50}")
print("📊  KPI SNAPSHOT")
print(f"{'─'*50}")
for k, v in kpi_snapshot.items():
    print(f"  {k:<35} {v:>12,.2f}")
print(f"{'─'*50}")
print("\n🎉  All KPIs computed and saved to ./data/processed/")
