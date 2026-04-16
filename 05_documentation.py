"""
╔══════════════════════════════════════════════════════════════════════╗
║      AI-POWERED BI DASHBOARD — COMPLETE SETUP & DOCUMENTATION        ║
║      Tableau + Python (TabPy) Integration Guide                      ║
╚══════════════════════════════════════════════════════════════════════╝

Author : Senior Data Scientist & BI Developer
Stack  : Tableau Desktop / Public | Python 3.9+ | TabPy | Pandas | Scikit-learn | Prophet
───────────────────────────────────────────────────────────────────────

TABLE OF CONTENTS
═════════════════
  1.  Project Architecture
  2.  Environment Setup
  3.  Data Pipeline
  4.  ML Model Documentation
  5.  KPI Definitions & Formulas
  6.  TabPy Integration (Step-by-Step)
  7.  Tableau Dashboard Build Guide
  8.  What-If & Scenario Analysis
  9.  Smart Insights Engine
  10. Deployment Guide
  11. Troubleshooting

───────────────────────────────────────────────────────────────────────
1. PROJECT ARCHITECTURE
───────────────────────────────────────────────────────────────────────

  ┌─────────────────────────────────────────────────────────────────┐
  │                    DATA SOURCES                                  │
  │  CSV / SQL / Excel / Real-time API                              │
  └─────────────────────┬───────────────────────────────────────────┘
                         │
                         ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │              PYTHON DATA PIPELINE (Pandas)                       │
  │  01_generate_dataset.py  →  Raw data generation / ingestion     │
  │  02_kpi_engine.py        →  Feature engineering + KPIs          │
  │  03_ml_forecasting.py    →  LR + ARIMA + Prophet + Ensemble     │
  └─────────────────────┬───────────────────────────────────────────┘
                         │
              ┌──────────┴──────────┐
              │                     │
              ▼                     ▼
  ┌───────────────────┐   ┌─────────────────────────────────────────┐
  │   CSV Exports     │   │         TABPY SERVER (port 9004)         │
  │  (for Tableau     │   │  04_tabpy_integration.py                 │
  │   data source)    │   │  • SalesForecastLR                       │
  └────────┬──────────┘   │  • SalesForecastProphet                  │
           │              │  • WhatIfRevenue                          │
           │              │  • ScenarioForecast                       │
           │              │  • CLVSegmentScore                        │
           │              │  • SmartInsight                           │
           │              └────────────┬────────────────────────────┘
           │                           │
           └──────────────┬────────────┘
                          │
                          ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │                  TABLEAU DASHBOARD                               │
  │  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌──────────┐  │
  │  │Sales        │ │Trend        │ │Predictive   │ │What-If   │  │
  │  │Overview     │ │Analysis     │ │Analytics    │ │Analysis  │  │
  │  └─────────────┘ └─────────────┘ └─────────────┘ └──────────┘  │
  │  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐              │
  │  │KPI Tracker  │ │Scenario Sim │ │Smart Insights│              │
  │  └─────────────┘ └─────────────┘ └─────────────┘              │
  └─────────────────────────────────────────────────────────────────┘

───────────────────────────────────────────────────────────────────────
2. ENVIRONMENT SETUP
───────────────────────────────────────────────────────────────────────

  STEP 1 — Python Environment
  ───────────────────────────
  # Create isolated environment
  python -m venv bi_dashboard_env
  source bi_dashboard_env/bin/activate     # macOS/Linux
  bi_dashboard_env\\Scripts\\activate      # Windows

  STEP 2 — Install Dependencies
  ──────────────────────────────
  pip install pandas numpy scikit-learn statsmodels prophet
  pip install tabpy tabpy-client
  pip install openpyxl sqlalchemy     # optional: Excel/SQL connectors

  Full requirements.txt:
  ┌─────────────────────────────────────────────────────────────┐
  │  pandas>=2.0.0          numpy>=1.24.0                        │
  │  scikit-learn>=1.3.0    statsmodels>=0.14.0                  │
  │  prophet>=1.1.5         tabpy>=2.9.0                         │
  │  tabpy-client>=2.9.0    openpyxl>=3.1.0                      │
  └─────────────────────────────────────────────────────────────┘

  STEP 3 — Tableau Desktop
  ─────────────────────────
  Minimum version: Tableau Desktop 2019.3 (TabPy support)
  Recommended    : Tableau Desktop 2023.x or later
  Download       : https://www.tableau.com/products/desktop

───────────────────────────────────────────────────────────────────────
3. DATA PIPELINE
───────────────────────────────────────────────────────────────────────

  Run scripts in order:
  ┌────────────────────────────────────────────────────────────────┐
  │  python 01_generate_dataset.py    # ~30 sec                    │
  │  python 02_kpi_engine.py          # ~10 sec                    │
  │  python 03_ml_forecasting.py      # ~2-5 min (Prophet training)│
  └────────────────────────────────────────────────────────────────┘

  Output Files:
  ┌─ data/ ───────────────────────────────────────────────────────┐
  │  ├── sales_transactions.csv     49,531 rows × 16 cols          │
  │  ├── customers.csv               2,000 rows × 7  cols          │
  │  ├── marketing_spend.csv           180 rows × 4  cols          │
  │  ├── monthly_summary.csv           900 rows × 12 cols          │
  │  ├── processed/                                                 │
  │  │   ├── daily_kpis.csv          1,096 rows (daily metrics)    │
  │  │   ├── monthly_kpis.csv           36 rows (monthly metrics)  │
  │  │   ├── customer_clv.csv         2,000 rows (CLV per cust)    │
  │  │   ├── churn_metrics.csv            3 rows (by segment)      │
  │  │   ├── region_scorecard.csv        25 rows (region×category) │
  │  │   ├── ml_features.csv         1,066 rows (ML feature set)   │
  │  │   └── kpi_snapshot.csv           10 KPI summary values      │
  │  └── forecasts/                                                 │
  │      ├── linear_regression_forecast.csv                        │
  │      ├── arima_forecast.csv                                     │
  │      ├── prophet_forecast.csv                                   │
  │      ├── ensemble_forecast.csv                                  │
  │      ├── model_metrics.csv                                      │
  │      └── smart_insights.json                                    │
  └───────────────────────────────────────────────────────────────┘

  SQL Alternative — connect to PostgreSQL:
  ┌─────────────────────────────────────────────────────────────────┐
  │  from sqlalchemy import create_engine                           │
  │  engine = create_engine('postgresql://user:pass@host:5432/db')  │
  │  sales_df.to_sql('sales_transactions', engine, if_exists='replace')│
  └─────────────────────────────────────────────────────────────────┘

───────────────────────────────────────────────────────────────────────
4. ML MODEL DOCUMENTATION
───────────────────────────────────────────────────────────────────────

  MODEL 1 — LINEAR REGRESSION
  ────────────────────────────
  Purpose   : Baseline trend + seasonality forecast
  Features  : t (time index), t², Fourier terms (k=1,2,3), month, quarter, is_q4
  Strengths : Fast, interpretable, good trend capture
  Weaknesses: Assumes linear trend; poor with structural breaks
  MAPE      : ~3.5%  (our dataset)

  Model Formula:
    Revenue(t) = β₀ + β₁t + β₂t² + Σₖ[αₖsin(2πkt/12) + γₖcos(2πkt/12)] + ε

  MODEL 2 — ARIMA(p, d, q)
  ─────────────────────────
  Purpose   : Stationary time series forecasting
  Selection : ADF test → d=1 (non-stationary); Grid search over p∈[0,3], q∈[0,2]
  Best Order: (0, 1, 2) — AIC=960.8
  Strengths : Handles autocorrelation well; statistically rigorous
  Weaknesses: Poor with seasonality alone; no exogenous variables here
  MAPE      : ~18% (ARIMA gets lower weight in ensemble)

  MODEL 3 — PROPHET
  ──────────────────
  Purpose   : Industry-grade forecasting with automatic seasonality
  Config    :
    • yearly_seasonality = True
    • seasonality_mode   = multiplicative (scales with revenue level)
    • changepoint_prior_scale = 0.05 (conservative trend changes)
    • interval_width = 0.95
  Strengths : Handles seasonality, holidays, missing data natively
  Weaknesses: Requires ≥1 year of data; slower training
  MAPE      : ~2.0%  ← best individual model

  ENSEMBLE (Weighted Average)
  ────────────────────────────
  Weight formula: wᵢ = (1/MAPEᵢ) / Σⱼ(1/MAPEⱼ)

  Typical weights:
    Prophet          : ~60%  (lowest error → highest weight)
    Linear Regression: ~34%
    ARIMA            :  ~6%

  Confidence Intervals:
    80% CI = forecast ± 1.28σ   (σ from in-sample residuals)
    95% CI = forecast ± 1.96σ

───────────────────────────────────────────────────────────────────────
5. KPI DEFINITIONS & FORMULAS
───────────────────────────────────────────────────────────────────────

  REVENUE GROWTH RATE (MoM)
    Formula : (Revenue_t - Revenue_{t-1}) / Revenue_{t-1} × 100
    Target  : > 5% MoM for healthy growth
    Color   : Green ≥ 5% | Yellow 0-5% | Red < 0%

  REVENUE GROWTH RATE (YoY)
    Formula : (Revenue_t - Revenue_{t-12}) / Revenue_{t-12} × 100
    Target  : > 10% YoY

  PROFIT MARGIN
    Formula : (Revenue - COGS) / Revenue × 100
    Target  : > 25% (varies by industry)
    Color   : Green > 30% | Yellow 20-30% | Red < 20%

  CUSTOMER LIFETIME VALUE (CLV)
    Formula : AOV × Purchase_Frequency × Expected_Lifespan_months
    where:
      AOV = Total Revenue / Total Orders
      Purchase Frequency = Orders / (Tenure_days / 30)
      Expected Lifespan  = {Premium: 36m, Regular: 18m, Occasional: 9m}

  CUSTOMER CHURN RATE
    Formula : Churned_Customers / Total_Customers × 100
    Target  : < 5% monthly for B2B; < 2% for Premium segment
    Color   : Green < 5% | Yellow 5-20% | Red > 20%

  AVERAGE ORDER VALUE (AOV)
    Formula : Total Revenue / Number of Orders
    Use     : Track alongside conversion for revenue efficiency

  PERFORMANCE SCORE (0-100)
    Formula : 0.6 × Revenue_normalized + 0.4 × Margin_normalized
    Purpose : Single composite score for ranking regions/products

  SEASONALITY INDEX
    Formula : Daily_Revenue / 90-day Rolling Average
    Use     : Values > 1.2 = peak season; < 0.8 = trough season

───────────────────────────────────────────────────────────────────────
6. TABPY INTEGRATION — STEP BY STEP
───────────────────────────────────────────────────────────────────────

  TERMINAL 1 — Start TabPy Server
  ─────────────────────────────────
  pip install tabpy
  tabpy
  # Server starts at http://localhost:9004

  TERMINAL 2 — Deploy Functions
  ──────────────────────────────
  python 04_tabpy_integration.py --deploy

  TABLEAU — Connect to TabPy
  ──────────────────────────
  1. Open Tableau Desktop
  2. Help → Settings and Performance → Manage External Service Connection
  3. Select: TabPy / Analytics Extensions
  4. Server: localhost    Port: 9004
  5. Click "Test Connection" → should show ✅ Success
  6. Click OK

  TABLEAU — Connect Data Sources
  ───────────────────────────────
  1. Data → New Data Source → Text File
  2. Navigate to data/processed/monthly_kpis.csv
  3. Repeat for: daily_kpis.csv, ensemble_forecast.csv, region_scorecard.csv

  TABLEAU — Create Calculated Fields
  ────────────────────────────────────
  (See 04_tabpy_integration.py --formulas for full list)

  Key calculated field for forecast:
  ┌──────────────────────────────────────────────────────────────┐
  │ Name: [ML Forecast Revenue]                                  │
  │ Formula:                                                     │
  │   SCRIPT_REAL(                                               │
  │     "return TabPy().query('SalesForecastProphet',            │
  │      _arg1)['response']",                                    │
  │     DATEPART('epoch', [Date])                                │
  │   )                                                          │
  └──────────────────────────────────────────────────────────────┘

───────────────────────────────────────────────────────────────────────
7. TABLEAU DASHBOARD BUILD GUIDE
───────────────────────────────────────────────────────────────────────

  SHEET 1 — Sales Overview (use: sales_transactions.csv)
  ────────────────────────────────────────────────────
  • Rows: SUM(Revenue)  |  Cols: MONTH(Date) + YEAR(Date)
  • Mark: Line  |  Color: Year
  • Add Reference Line: Average Revenue
  • Filters: Region, Category, Date Range
  • Tooltip: Revenue, Orders, Profit Margin %

  SHEET 2 — Regional Heatmap (use: region_scorecard.csv)
  ───────────────────────────────────────────────────────
  • Rows: Region  |  Cols: Category
  • Mark: Square  |  Color: SUM(Revenue) or Perf Score
  • Color: Red-Yellow-Green diverging
  • Size: SUM(Total Orders)

  SHEET 3 — ML Forecast (use: ensemble_forecast.csv)
  ───────────────────────────────────────────────────
  • Combine actual + forecast via union/blend
  • Rows: Revenue  |  Cols: Date
  • Three lines: Actual, Base Forecast, Upper/Lower CI
  • Color: Actual=Blue, Forecast=Purple, CI=shaded

  SHEET 4 — KPI Dashboard
  ─────────────────────────
  • Use TEXT marks for KPI values
  • Calculated fields for growth indicators
  • Color based on threshold rules (see KPI Definitions)
  • Add conditional formatting with IF/THEN color rules

  SHEET 5 — What-If Analysis
  ───────────────────────────
  • Create Parameters: Price Change %, Demand Change %
  • Create Calculated Field using SCRIPT_REAL (see above)
  • Bar chart: Baseline vs Adjusted Revenue
  • Gauge chart or bullet chart for visual clarity

  LAYOUT TIPS
  ────────────
  • Dashboard size: 1400×900 (Fixed) or Automatic
  • Use Floating containers for KPI tiles at top
  • Apply consistent color scheme: #4f8ef7 (blue), #22c55e (green), #ef4444 (red)
  • Add Navigation buttons between dashboards
  • Enable tooltip previews with viz-in-tooltip

───────────────────────────────────────────────────────────────────────
8. WHAT-IF & SCENARIO ANALYSIS
───────────────────────────────────────────────────────────────────────

  WHAT-IF MODEL
  ──────────────
  Inputs  : Base Revenue, Price Change %, Demand Change %, Marketing Δ%
  Engine  : Elasticity-adjusted revenue model
  Formula :
    Qty_Adj    = Demand% + Elasticity × Price%     (Elasticity = -1.2)
    Price_Eff  = Base × Price%
    Demand_Eff = Base × Qty_Adj
    Mkt_Eff    = Base × Mkt% × 0.15               (15% marketing ROI)
    Adjusted   = Base + Price_Eff + Demand_Eff + Mkt_Eff

  SCENARIO SIMULATION
  ────────────────────
  Best Case  = Base Forecast × 1.15  (+15% uplift)
  Base Case  = Ensemble Forecast
  Worst Case = Base Forecast × 0.85  (-15% downside)

  TABLEAU PARAMETER (Scenario Selector)
  ─────────────────────────────────────
  Parameter: [Scenario]
    Type: String
    Values: best | base | worst
  Use in calculated field (Calc 4 from Section 6)

───────────────────────────────────────────────────────────────────────
9. SMART INSIGHTS ENGINE
───────────────────────────────────────────────────────────────────────

  Auto-generated insights logic:
  • Trend analysis: Linear slope over window → % change/period
  • Seasonal detection: Seasonality Index > 1.2 / < 0.8
  • Anomaly detection: Z-score > 2 on revenue
  • Comparative: Region/Product vs global mean

  Output examples:
  "📈 Sales expected to increase by 12.8% over next 12 months"
  "⚠️ Region South shows -8.3% decline trend — action needed"
  "🌟 Electronics is top performer with 91/100 performance score"
  "💡 Q4 seasonality strong: 1.45× average — plan inventory ahead"

  Tableau tooltip integration:
    Add [Smart Insight] calculated field to tooltip text
    Format: "💡 Insight: " + [Smart Insight]

───────────────────────────────────────────────────────────────────────
10. DEPLOYMENT GUIDE
───────────────────────────────────────────────────────────────────────

  OPTION A — Tableau Public (Free)
  ──────────────────────────────────
  1. Extract data to .hyper file (will lose TabPy live calls)
  2. Save as Packaged Workbook (.twbx)
  3. Tableau Desktop → Server → Tableau Public → Save to Public
  Note: TabPy calculated fields must be replaced with pre-computed values

  OPTION B — Tableau Server (Enterprise)
  ────────────────────────────────────────
  1. Deploy TabPy server on same network as Tableau Server
     tabpy --config tabpy_config.conf
  2. Configure TabPy URL in Tableau Server Settings
  3. Publish workbook: Server → Publish Workbook
  4. Schedule data refreshes with Tableau Schedules

  OPTION C — Docker Deployment
  ─────────────────────────────
  ┌─────────────────────────────────────────────────────────────┐
  │  # Dockerfile for TabPy                                     │
  │  FROM python:3.9-slim                                       │
  │  RUN pip install tabpy prophet scikit-learn pandas          │
  │  COPY . /app                                                │
  │  WORKDIR /app                                               │
  │  RUN python 01_generate_dataset.py                          │
  │  RUN python 02_kpi_engine.py                                │
  │  RUN python 03_ml_forecasting.py                            │
  │  EXPOSE 9004                                                │
  │  CMD ["tabpy"]                                              │
  └─────────────────────────────────────────────────────────────┘
  docker build -t bi-dashboard .
  docker run -p 9004:9004 bi-dashboard

  REAL-TIME DATA REFRESH
  ───────────────────────
  Option 1: Schedule Python scripts via cron (Linux) or Task Scheduler (Windows)
    cron: 0 2 * * * /path/to/python /path/to/02_kpi_engine.py

  Option 2: Tableau Prep Flow → automate pipeline
  Option 3: Airflow DAG for full orchestration

───────────────────────────────────────────────────────────────────────
11. TROUBLESHOOTING
───────────────────────────────────────────────────────────────────────

  ERROR: "TabPy server connection failed"
  ➜ Check TabPy is running: curl http://localhost:9004/info
  ➜ Verify firewall allows port 9004
  ➜ In Tableau: Help → External Service → Test Connection

  ERROR: "SCRIPT_REAL returned null"
  ➜ Function may not be deployed. Run: python 04_tabpy_integration.py --deploy
  ➜ Check TabPy logs: tabpy logs at startup show deployed endpoints
  ➜ Verify data file paths match in deployed function

  ERROR: "Prophet installation failed"
  ➜ Install separately: pip install prophet
  ➜ On Windows may need: pip install pystan==2.19.1.1 first

  ERROR: "Calculated field SCRIPT_REAL not available"
  ➜ Tableau version must be ≥ 2019.3
  ➜ Enable analytics extensions in Tableau Server settings

  PERFORMANCE: Slow dashboard loading
  ➜ Pre-compute and cache forecasts (already done via CSV exports)
  ➜ Reduce LOD expressions; use context filters
  ➜ Use Tableau extracts instead of live connections
  ➜ Limit rows with Date filters as first filter applied

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
QUICK START CHECKLIST
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  □ 1. Install Python dependencies (pip install -r requirements.txt)
  □ 2. Run 01_generate_dataset.py
  □ 3. Run 02_kpi_engine.py
  □ 4. Run 03_ml_forecasting.py
  □ 5. Start TabPy: tabpy
  □ 6. Run 04_tabpy_integration.py --deploy
  □ 7. Open Tableau → Connect to data/processed/*.csv
  □ 8. Configure External Service Connection (localhost:9004)
  □ 9. Build sheets using calculated fields from Section 6
  □ 10. Assemble dashboard and publish
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

print(__doc__)
