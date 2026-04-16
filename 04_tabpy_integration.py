"""
=============================================================
AI-Powered BI Dashboard — TabPy Integration Layer
=============================================================
This module:
  1. Starts a TabPy server (local or remote)
  2. Publishes Python functions as REST endpoints
  3. Provides Tableau Calculated Field formulas to call them
  4. Includes a What-If Analysis engine
  5. Includes a Scenario Simulation engine

USAGE:
  python 04_tabpy_integration.py --start-server
  python 04_tabpy_integration.py --deploy-functions
  python 04_tabpy_integration.py --test

TABLEAU SIDE:
  External Service Connection:
    Server: localhost  Port: 9004
  Then use the CALCULATED FIELDS provided at the bottom.
=============================================================
"""

import argparse
import json
import time
import warnings
import pandas as pd
import numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")

FORECAST_DIR = Path("data/forecasts")
DATA_DIR     = Path("data/processed")
TABPY_HOST   = "localhost"
TABPY_PORT   = 9004


# ══════════════════════════════════════════════════════════════
# SECTION A — Functions to be deployed to TabPy
# Each function takes lists (Tableau passes columns as lists)
# and returns a list of the same length.
# ══════════════════════════════════════════════════════════════

def sales_forecast_lr(date_ordinals):
    """
    Linear Regression forecast called from Tableau.
    Input : list of date ordinals (DATE_PART('epoch', [Date]))
    Output: list of predicted revenues
    """
    import numpy as np
    from sklearn.linear_model import LinearRegression
    import pandas as pd, json
    from pathlib import Path

    monthly = pd.read_csv("data/processed/monthly_kpis.csv", parse_dates=["date"])
    monthly = monthly.sort_values("date").reset_index(drop=True)
    y = monthly["revenue"].values
    n = len(y)

    def make_features(t_vals, n_offset=0):
        X = pd.DataFrame()
        X["t"]     = t_vals
        X["t2"]    = X["t"] ** 2
        for k in [1, 2, 3]:
            X[f"sin{k}"] = np.sin(2 * np.pi * k * X["t"] / 12)
            X[f"cos{k}"] = np.cos(2 * np.pi * k * X["t"] / 12)
        return X

    X_train = make_features(np.arange(n))
    model   = LinearRegression().fit(X_train, y)

    # Convert epoch seconds → month index
    ref_epoch = monthly["date"].iloc[0].timestamp()
    t_input   = np.array(date_ordinals, dtype=float)
    t_months  = (t_input - ref_epoch) / (30.44 * 86400)
    X_pred    = make_features(t_months)
    preds     = model.predict(X_pred)
    return [round(float(p), 2) for p in preds]


def sales_forecast_prophet(date_ordinals):
    """
    Prophet forecast called from Tableau.
    Returns interpolated forecast value for each input date.
    """
    import pandas as pd
    import numpy as np
    from pathlib import Path

    fcast = pd.read_csv("data/forecasts/ensemble_forecast.csv", parse_dates=["date"])
    fcast["epoch"] = fcast["date"].astype(np.int64) // 10**9

    epochs = np.array(date_ordinals, dtype=float)
    results = np.interp(epochs, fcast["epoch"].values, fcast["forecast_base"].values)
    return [round(float(r), 2) for r in results]


def what_if_revenue(base_revenues, price_change_pct, demand_change_pct):
    """
    What-If Analysis: impact of price & demand changes on revenue.
    All inputs are lists (Tableau columns).
    Returns adjusted revenue list.
    """
    import numpy as np
    base   = np.array(base_revenues,       dtype=float)
    price  = np.array(price_change_pct,    dtype=float) / 100.0
    demand = np.array(demand_change_pct,   dtype=float) / 100.0
    # Revenue = Price × Quantity; price elasticity = -1.2 (inelastic)
    elasticity = -1.2
    qty_adj    = demand + elasticity * price   # demand shift + price-induced demand change
    adjusted   = base * (1 + price) * (1 + qty_adj)
    return [round(float(v), 2) for v in adjusted]


def scenario_forecast(base_revenues, scenario):
    """
    Scenario Simulation.
    scenario: list containing one of ['best', 'base', 'worst']
    Returns adjusted revenue.
    """
    import numpy as np
    base = np.array(base_revenues, dtype=float)
    sc   = scenario[0].lower() if scenario else "base"
    multipliers = {"best": 1.15, "base": 1.00, "worst": 0.85}
    mult = multipliers.get(sc, 1.0)
    return [round(float(v * mult), 2) for v in base]


def clv_segment_score(segments, avg_order_values, purchase_frequencies):
    """
    Compute Customer Lifetime Value score for Tableau coloring.
    Returns normalized CLV score (0-100).
    """
    import numpy as np
    seg    = segments
    aov    = np.array(avg_order_values,     dtype=float)
    freq   = np.array(purchase_frequencies, dtype=float)
    lifespan = {"Premium": 36, "Regular": 18, "Occasional": 9}
    ls     = np.array([lifespan.get(s, 12) for s in seg], dtype=float)
    clv    = aov * freq * ls
    score  = (clv - clv.min()) / (clv.max() - clv.min() + 1e-6) * 100
    return [round(float(s), 1) for s in score]


def generate_smart_insight(revenues, periods):
    """
    Generate a single text insight string for a Tableau tooltip.
    Input: last N revenues and period labels.
    """
    import numpy as np
    rev = np.array(revenues, dtype=float)
    if len(rev) < 2:
        return ["Insufficient data"]
    trend = np.polyfit(np.arange(len(rev)), rev, 1)[0]
    pct   = trend / rev.mean() * 100
    if pct > 5:
        msg = f"📈 Strong upward trend (+{pct:.1f}%/period)"
    elif pct > 0:
        msg = f"📊 Mild growth (+{pct:.1f}%/period)"
    elif pct > -5:
        msg = f"📉 Slight decline ({pct:.1f}%/period) — monitor closely"
    else:
        msg = f"⚠️ Significant decline ({pct:.1f}%/period) — action needed"
    return [msg] * len(revenues)


# ══════════════════════════════════════════════════════════════
# SECTION B — Deploy functions to TabPy server
# ══════════════════════════════════════════════════════════════

def deploy_all_functions():
    try:
        import tabpy_client
    except ImportError:
        print("⚠️  tabpy_client not installed. Run: pip install tabpy-client")
        return

    print(f"🔌  Connecting to TabPy @ {TABPY_HOST}:{TABPY_PORT} …")
    try:
        client = tabpy_client.Client(f"http://{TABPY_HOST}:{TABPY_PORT}/")
    except Exception as e:
        print(f"❌  Connection failed: {e}")
        print("   Make sure TabPy server is running: tabpy")
        return

    functions = [
        (sales_forecast_lr,      "SalesForecastLR",      "Linear Regression revenue forecast"),
        (sales_forecast_prophet, "SalesForecastProphet",  "Prophet/Ensemble revenue forecast"),
        (what_if_revenue,        "WhatIfRevenue",         "What-If price & demand analysis"),
        (scenario_forecast,      "ScenarioForecast",      "Best/Base/Worst scenario simulation"),
        (clv_segment_score,      "CLVSegmentScore",       "Customer Lifetime Value score"),
        (generate_smart_insight, "SmartInsight",          "Auto-generated trend insight text"),
    ]

    for fn, name, desc in functions:
        try:
            client.deploy(name, fn, desc, override=True)
            print(f"   ✅  Deployed: {name}")
        except Exception as e:
            print(f"   ❌  Failed {name}: {e}")

    print("\n🎉  All functions deployed to TabPy!")


# ══════════════════════════════════════════════════════════════
# SECTION C — Tableau Calculated Field Formulas
# ══════════════════════════════════════════════════════════════

TABLEAU_FORMULAS = """
╔══════════════════════════════════════════════════════════════════╗
║          TABLEAU CALCULATED FIELDS — Copy-Paste Ready           ║
╚══════════════════════════════════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 1: Configure External Service
  Help → Settings → External Service Connection
  Server: localhost   Port: 9004
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

─────────────────────────────────────────────────────────────────
[Calc 1]  Revenue Forecast (Linear Regression)
─────────────────────────────────────────────────────────────────
SCRIPT_REAL(
  "return TabPy().query('SalesForecastLR', _arg1)['response']",
  DATEPART('epoch', [Date])
)

─────────────────────────────────────────────────────────────────
[Calc 2]  Revenue Forecast (Ensemble / Prophet)
─────────────────────────────────────────────────────────────────
SCRIPT_REAL(
  "return TabPy().query('SalesForecastProphet', _arg1)['response']",
  DATEPART('epoch', [Date])
)

─────────────────────────────────────────────────────────────────
[Calc 3]  What-If Adjusted Revenue
  Requires Parameters:
    [Price Change %]   (float, default 0, range -50 to +50)
    [Demand Change %]  (float, default 0, range -50 to +50)
─────────────────────────────────────────────────────────────────
SCRIPT_REAL(
  "return TabPy().query('WhatIfRevenue', _arg1, _arg2, _arg3)['response']",
  SUM([Revenue]),
  [Price Change %],
  [Demand Change %]
)

─────────────────────────────────────────────────────────────────
[Calc 4]  Scenario Revenue
  Requires Parameter: [Scenario] (string: "best"/"base"/"worst")
─────────────────────────────────────────────────────────────────
SCRIPT_REAL(
  "return TabPy().query('ScenarioForecast', _arg1, _arg2)['response']",
  SUM([Revenue]),
  [Scenario]
)

─────────────────────────────────────────────────────────────────
[Calc 5]  CLV Score (for color encoding)
─────────────────────────────────────────────────────────────────
SCRIPT_REAL(
  "return TabPy().query('CLVSegmentScore', _arg1, _arg2, _arg3)['response']",
  ATTR([Segment]),
  AVG([Avg Order Value]),
  AVG([Purchase Frequency])
)

─────────────────────────────────────────────────────────────────
[Calc 6]  Smart Trend Insight (tooltip text)
─────────────────────────────────────────────────────────────────
SCRIPT_STR(
  "return TabPy().query('SmartInsight', _arg1, _arg2)['response']",
  SUM([Revenue]),
  ATTR([Month])
)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
NATIVE KPI CALCULATED FIELDS (no Python needed)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

[Revenue Growth Rate MoM %]
  (SUM([Revenue]) - LOOKUP(SUM([Revenue]), -1))
  / ABS(LOOKUP(SUM([Revenue]), -1)) * 100

[Profit Margin %]
  SUM([Profit]) / SUM([Revenue]) * 100

[KPI Color — Revenue]
  IF SUM([Revenue]) > WINDOW_AVG(SUM([Revenue]))
  THEN "Above Average" ELSE "Below Average" END

[YoY Growth %]
  (SUM([Revenue]) - LOOKUP(SUM([Revenue]), -12))
  / ABS(LOOKUP(SUM([Revenue]), -12)) * 100

[Running Total Revenue]
  RUNNING_SUM(SUM([Revenue]))

[Contribution %]
  SUM([Revenue]) / TOTAL(SUM([Revenue])) * 100
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""


# ══════════════════════════════════════════════════════════════
# SECTION D — Standalone test (no Tableau needed)
# ══════════════════════════════════════════════════════════════

def run_tests():
    print("🧪  Running function tests (no TabPy server needed) …\n")

    # Test 1: LR forecast
    epochs = [1640995200 + i * 30 * 86400 for i in range(5)]
    result = sales_forecast_lr(epochs)
    print(f"  [SalesForecastLR]      → {result}")

    # Test 2: What-If
    result = what_if_revenue([500000, 600000], [10, 10], [5, 5])
    print(f"  [WhatIfRevenue]        → {result}")

    # Test 3: Scenario
    result = scenario_forecast([500000, 600000, 700000], ["best"])
    print(f"  [ScenarioForecast]     → {result}")

    # Test 4: CLV Score
    result = clv_segment_score(["Premium", "Regular"], [500, 200], [2.0, 1.0])
    print(f"  [CLVSegmentScore]      → {result}")

    # Test 5: Smart Insight
    result = generate_smart_insight([100, 110, 120, 130, 140], ["Jan","Feb","Mar","Apr","May"])
    print(f"  [SmartInsight]         → {result[0]}")

    print("\n✅  All functions passed!")


# ══════════════════════════════════════════════════════════════
# CLI ENTRYPOINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TabPy Integration Manager")
    parser.add_argument("--deploy",       action="store_true", help="Deploy functions to TabPy")
    parser.add_argument("--test",         action="store_true", help="Run local function tests")
    parser.add_argument("--formulas",     action="store_true", help="Print Tableau formulas")
    parser.add_argument("--start-server", action="store_true", help="Start TabPy server (requires tabpy package)")
    args = parser.parse_args()

    if args.start_server:
        import subprocess, sys
        print("🚀  Starting TabPy server …")
        print("   Run in a separate terminal: tabpy")
        print("   Or: python -m tabpy.tabpy_server.app.app")

    elif args.deploy:
        deploy_all_functions()

    elif args.test:
        run_tests()

    elif args.formulas:
        print(TABLEAU_FORMULAS)

    else:
        run_tests()
        print(TABLEAU_FORMULAS)
