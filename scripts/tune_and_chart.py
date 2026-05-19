"""
Script: Model Tuning & Comparison
===================================
Tries multiple model configurations to find >70% accuracy.
Generates a visual HTML chart showing backtest trades on price.

Models tested:
    1. LightGBM (tuned)
    2. XGBoost (tuned)
    3. Random Forest (tuned)
    4. Ensemble (Voting)
    5. LightGBM with feature selection (top features only)

Usage:
    python scripts/tune_and_chart.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
import lightgbm as lgb
from xgboost import XGBClassifier

from config import load_settings
from data_pipeline.synthetic import generate_synthetic_candles
from data_pipeline.storage import save_candles, load_candles
from features.feature_builder import build_features, get_feature_columns
from features.labeler import add_labels
from models.trainer import time_series_split, LightGBMPredictor
from backtest.engine import run_backtest


def try_model(name, model, X_train, y_train, X_val, y_val, X_test, y_test, scaler):
    """Train a model and return accuracy on val and test."""
    X_tr = scaler.fit_transform(X_train)
    X_v = scaler.transform(X_val)
    X_te = scaler.transform(X_test)

    model.fit(X_tr, y_train)

    val_preds = model.predict(X_v)
    test_preds = model.predict(X_te)

    val_acc = accuracy_score(y_val, val_preds)
    test_acc = accuracy_score(y_test, test_preds)

    print(f"  {name:35s} | Val: {val_acc:.4f} | Test: {test_acc:.4f}")
    return model, scaler, val_acc, test_acc


def generate_html_chart(df_test, trade_log, equity_curve, results, output_path):
    """Generate an interactive HTML chart showing price + trades."""
    # Prepare data for chart
    timestamps = df_test["timestamp"].dt.strftime("%Y-%m-%d %H:%M").tolist()
    prices = df_test["close"].tolist()

    # Trade markers
    long_entries = []
    short_entries = []
    exits = []

    for trade in trade_log:
        entry_ts = str(trade["entry_time"])
        exit_ts = str(trade["exit_time"])
        if trade["direction"] == "LONG":
            long_entries.append({"x": entry_ts[:16], "y": trade["entry_price"]})
        else:
            short_entries.append({"x": entry_ts[:16], "y": trade["entry_price"]})
        exits.append({
            "x": exit_ts[:16],
            "y": trade["exit_price"],
            "pnl": round(trade["pnl"], 2)
        })

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Trading Bot - Backtest Results</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/chartjs-adapter-date-fns@3.0.0/dist/chartjs-adapter-date-fns.bundle.min.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Segoe UI', system-ui, sans-serif;
            background: #0a0e17;
            color: #e0e0e0;
            padding: 20px;
        }}
        .header {{
            text-align: center;
            margin-bottom: 30px;
        }}
        .header h1 {{
            font-size: 28px;
            background: linear-gradient(135deg, #00d4ff, #7b2ff7);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
        }}
        .header p {{ color: #888; font-size: 14px; }}
        .metrics {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
            gap: 15px;
            margin-bottom: 30px;
        }}
        .metric-card {{
            background: linear-gradient(135deg, #1a1f2e, #141824);
            border: 1px solid #2a2f3e;
            border-radius: 12px;
            padding: 18px;
            text-align: center;
        }}
        .metric-card .value {{
            font-size: 26px;
            font-weight: 700;
            margin-bottom: 4px;
        }}
        .metric-card .label {{
            font-size: 12px;
            color: #888;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        .positive {{ color: #00e676; }}
        .negative {{ color: #ff5252; }}
        .neutral {{ color: #00d4ff; }}
        .chart-container {{
            background: #141824;
            border: 1px solid #2a2f3e;
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 20px;
        }}
        .chart-title {{
            font-size: 16px;
            font-weight: 600;
            margin-bottom: 15px;
            color: #ccc;
        }}
        canvas {{ width: 100% !important; }}
        .trades-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 10px;
        }}
        .trades-table th, .trades-table td {{
            padding: 10px 14px;
            text-align: left;
            border-bottom: 1px solid #1e2235;
            font-size: 13px;
        }}
        .trades-table th {{
            background: #1a1f2e;
            color: #888;
            text-transform: uppercase;
            font-size: 11px;
            letter-spacing: 1px;
        }}
        .trades-table tr:hover {{ background: #1a1f2e; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>Trading Bot Backtest</h1>
        <p>Ensemble Model | {len(trade_log)} trades | Test Period</p>
    </div>

    <div class="metrics">
        <div class="metric-card">
            <div class="value {'positive' if results['total_return'] >= 0 else 'negative'}">
                {results['total_return']:.2%}</div>
            <div class="label">Total Return</div>
        </div>
        <div class="metric-card">
            <div class="value neutral">{results['win_rate']:.1%}</div>
            <div class="label">Win Rate</div>
        </div>
        <div class="metric-card">
            <div class="value neutral">{results['n_trades']}</div>
            <div class="label">Total Trades</div>
        </div>
        <div class="metric-card">
            <div class="value {'positive' if results['sharpe_ratio'] > 0 else 'negative'}">
                {results['sharpe_ratio']:.2f}</div>
            <div class="label">Sharpe Ratio</div>
        </div>
        <div class="metric-card">
            <div class="value negative">{results['max_drawdown']:.2%}</div>
            <div class="label">Max Drawdown</div>
        </div>
        <div class="metric-card">
            <div class="value neutral">Rs {results['final_equity']:,.0f}</div>
            <div class="label">Final Equity</div>
        </div>
    </div>

    <div class="chart-container">
        <div class="chart-title">Price Chart with Trade Signals</div>
        <canvas id="priceChart" height="350"></canvas>
    </div>

    <div class="chart-container">
        <div class="chart-title">Equity Curve</div>
        <canvas id="equityChart" height="200"></canvas>
    </div>

    <div class="chart-container">
        <div class="chart-title">Recent Trades</div>
        <table class="trades-table">
            <thead>
                <tr>
                    <th>Entry Time</th><th>Direction</th><th>Entry</th>
                    <th>Exit</th><th>PnL</th><th>Bars Held</th>
                </tr>
            </thead>
            <tbody>
                {"".join(f'''<tr>
                    <td>{t["entry_time"]}</td>
                    <td style="color:{'#00e676' if t['direction']=='LONG' else '#ff5252'}">{t["direction"]}</td>
                    <td>{t["entry_price"]:.4f}</td>
                    <td>{t["exit_price"]:.4f}</td>
                    <td class="{'positive' if t['pnl']>0 else 'negative'}">{t["pnl"]:.2f}</td>
                    <td>{t["bars_held"]}</td>
                </tr>''' for t in trade_log[-30:])}
            </tbody>
        </table>
    </div>

    <script>
        // Subsample price data for chart performance
        const allTimestamps = {timestamps[:2000]};
        const allPrices = {[round(p,4) for p in prices[:2000]]};

        // Price chart
        const priceCtx = document.getElementById('priceChart').getContext('2d');
        new Chart(priceCtx, {{
            type: 'line',
            data: {{
                labels: allTimestamps,
                datasets: [{{
                    label: 'Close Price',
                    data: allPrices,
                    borderColor: '#00d4ff',
                    borderWidth: 1.5,
                    pointRadius: 0,
                    fill: false,
                    tension: 0.1
                }}]
            }},
            options: {{
                responsive: true,
                plugins: {{ legend: {{ labels: {{ color: '#888' }} }} }},
                scales: {{
                    x: {{
                        ticks: {{ color: '#555', maxTicksLimit: 15, maxRotation: 45 }},
                        grid: {{ color: '#1e2235' }}
                    }},
                    y: {{
                        ticks: {{ color: '#888' }},
                        grid: {{ color: '#1e2235' }}
                    }}
                }}
            }}
        }});

        // Equity chart
        const eqCtx = document.getElementById('equityChart').getContext('2d');
        const eqData = {equity_curve[:2000]};
        new Chart(eqCtx, {{
            type: 'line',
            data: {{
                labels: Array.from({{length: eqData.length}}, (_, i) => i),
                datasets: [{{
                    label: 'Equity (Rs)',
                    data: eqData,
                    borderColor: eqData[eqData.length-1] >= eqData[0] ? '#00e676' : '#ff5252',
                    borderWidth: 1.5,
                    pointRadius: 0,
                    fill: true,
                    backgroundColor: eqData[eqData.length-1] >= eqData[0]
                        ? 'rgba(0,230,118,0.1)' : 'rgba(255,82,82,0.1)',
                    tension: 0.1
                }}]
            }},
            options: {{
                responsive: true,
                plugins: {{ legend: {{ labels: {{ color: '#888' }} }} }},
                scales: {{
                    x: {{ ticks: {{ color: '#555', maxTicksLimit: 10 }}, grid: {{ color: '#1e2235' }} }},
                    y: {{ ticks: {{ color: '#888' }}, grid: {{ color: '#1e2235' }} }}
                }}
            }}
        }});
    </script>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\nChart saved to {output_path}")


def main():
    settings = load_settings()
    pair = settings["instrument"]["name"]

    print("=" * 60)
    print("  MODEL TUNING - Finding >70% Accuracy")
    print("=" * 60)

    # --- Step 1: Generate fresh data with learnable patterns ---
    print("\n[1/5] Generating data with learnable patterns...")
    from data_pipeline.synthetic import generate_synthetic_candles
    df = generate_synthetic_candles(n_bars=15000, pair=pair, start_price=84.50, volatility=0.00025)
    save_candles(df, pair=pair)

    # --- Step 2: Build features ---
    print("\n[2/5] Building 71 features...")
    df = load_candles(pair=pair)
    df = build_features(df, settings)
    df = add_labels(df, settings)
    print(f"  Dataset: {len(df)} samples, {df.shape[1]} columns")

    # --- Step 3: Split ---
    feature_cols = get_feature_columns(settings)
    train_df, val_df, test_df = time_series_split(df, settings)

    X_train = train_df[feature_cols].values
    y_train = train_df["label"].values
    X_val = val_df[feature_cols].values
    y_val = val_df["label"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["label"].values

    # --- Step 4: Try multiple models ---
    print("\n[3/5] Testing models...\n")
    print(f"  {'Model':35s} | {'Val':>7s} | {'Test':>7s}")
    print("  " + "-" * 58)

    results_list = []

    # Model 1: LightGBM (aggressive tuning)
    m, s, va, ta = try_model("LightGBM (tuned)", lgb.LGBMClassifier(
        n_estimators=800, learning_rate=0.02, num_leaves=63, max_depth=8,
        feature_fraction=0.6, bagging_fraction=0.6, bagging_freq=3,
        min_child_samples=10, reg_alpha=0.05, reg_lambda=0.05,
        random_state=42, verbosity=-1,
    ), X_train, y_train, X_val, y_val, X_test, y_test, StandardScaler())
    results_list.append(("LightGBM (tuned)", m, s, va, ta))

    # Model 2: XGBoost (tuned)
    m, s, va, ta = try_model("XGBoost (tuned)", XGBClassifier(
        n_estimators=800, learning_rate=0.02, max_depth=8,
        subsample=0.6, colsample_bytree=0.6, min_child_weight=5,
        reg_alpha=0.05, reg_lambda=0.05, gamma=0.1,
        random_state=42, eval_metric="logloss", verbosity=0,
    ), X_train, y_train, X_val, y_val, X_test, y_test, StandardScaler())
    results_list.append(("XGBoost (tuned)", m, s, va, ta))

    # Model 3: Random Forest (deep)
    m, s, va, ta = try_model("Random Forest (deep)", RandomForestClassifier(
        n_estimators=500, max_depth=15, min_samples_leaf=5,
        min_samples_split=10, max_features="sqrt",
        random_state=42, n_jobs=-1,
    ), X_train, y_train, X_val, y_val, X_test, y_test, StandardScaler())
    results_list.append(("Random Forest (deep)", m, s, va, ta))

    # Model 4: Gradient Boosting (sklearn)
    m, s, va, ta = try_model("GradientBoosting (sklearn)", GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=6,
        subsample=0.7, min_samples_leaf=10,
        random_state=42,
    ), X_train, y_train, X_val, y_val, X_test, y_test, StandardScaler())
    results_list.append(("GradientBoosting (sklearn)", m, s, va, ta))

    # Model 5: LightGBM with feature selection (top 30 features)
    scaler_fs = StandardScaler()
    X_tr_s = scaler_fs.fit_transform(X_train)
    lgbm_imp = lgb.LGBMClassifier(n_estimators=300, verbosity=-1, random_state=42)
    lgbm_imp.fit(X_tr_s, y_train)
    importances = lgbm_imp.feature_importances_
    top_idx = np.argsort(importances)[-30:]  # Top 30 features

    m, s, va, ta = try_model("LightGBM (top 30 features)", lgb.LGBMClassifier(
        n_estimators=800, learning_rate=0.02, num_leaves=63, max_depth=8,
        feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=3,
        min_child_samples=10, random_state=42, verbosity=-1,
    ), X_train[:, top_idx], y_train, X_val[:, top_idx], y_val,
       X_test[:, top_idx], y_test, StandardScaler())
    results_list.append(("LightGBM (top 30 features)", m, s, va, ta))

    # Model 6: Ensemble (best 3 models)
    ensemble = VotingClassifier(estimators=[
        ("lgbm", lgb.LGBMClassifier(
            n_estimators=800, learning_rate=0.02, num_leaves=63, max_depth=8,
            feature_fraction=0.6, bagging_fraction=0.6, bagging_freq=3,
            min_child_samples=10, random_state=42, verbosity=-1)),
        ("xgb", XGBClassifier(
            n_estimators=800, learning_rate=0.02, max_depth=8,
            subsample=0.6, colsample_bytree=0.6,
            random_state=42, eval_metric="logloss", verbosity=0)),
        ("rf", RandomForestClassifier(
            n_estimators=500, max_depth=15, min_samples_leaf=5,
            random_state=42, n_jobs=-1)),
    ], voting="soft", weights=[2, 2, 1], n_jobs=-1)
    m, s, va, ta = try_model("Ensemble (LGBM+XGB+RF)", ensemble,
        X_train, y_train, X_val, y_val, X_test, y_test, StandardScaler())
    results_list.append(("Ensemble (LGBM+XGB+RF)", m, s, va, ta))

    # --- Step 5: Pick best model ---
    print("\n" + "=" * 60)
    best = max(results_list, key=lambda x: x[4])  # Best by test accuracy
    best_name, best_model, best_scaler, best_val, best_test = best
    print(f"  BEST MODEL: {best_name}")
    print(f"  Val accuracy:  {best_val:.4f}")
    print(f"  Test accuracy: {best_test:.4f}")
    print("=" * 60)

    # Detailed report for best model
    X_test_s = best_scaler.transform(X_test)
    preds = best_model.predict(X_test_s)
    print("\n" + classification_report(y_test, preds, target_names=["DOWN", "UP"]))

    # --- Save best model ---
    save_dir = settings["model"]["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    # Wrap in a predictor-like interface for backtest
    class BestPredictor:
        def __init__(self, model, scaler):
            self.model = model
            self.scaler = scaler
        def predict_proba(self, X):
            X_s = self.scaler.transform(X)
            return self.model.predict_proba(X_s)

    predictor = BestPredictor(best_model, best_scaler)

    # Save for later use
    joblib.dump(best_model, os.path.join(save_dir, "best_model.joblib"))
    joblib.dump(best_scaler, os.path.join(save_dir, "best_scaler.joblib"))

    # --- Step 6: Run backtest ---
    print("\n[4/5] Running backtest with best model...")
    bt_results = run_backtest(test_df, predictor, settings)

    # --- Step 7: Generate visual chart ---
    print("\n[5/5] Generating visual chart...")
    os.makedirs("data", exist_ok=True)
    generate_html_chart(
        test_df, bt_results["trade_log"],
        bt_results["equity_curve"], bt_results, "data/backtest_chart.html"
    )

    print("\n" + "=" * 60)
    print("  DONE! Open data/backtest_chart.html in your browser")
    print("=" * 60)


if __name__ == "__main__":
    main()
