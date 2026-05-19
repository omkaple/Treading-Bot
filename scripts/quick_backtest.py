"""
Quick Backtest for any instrument
===================================
Usage:
    python scripts/quick_backtest.py ICICIBANK
    python scripts/quick_backtest.py RELIANCE
    python scripts/quick_backtest.py GOLDM
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

from config import load_settings
from config.instruments import get_preset, list_presets
from data_pipeline.synthetic import generate_synthetic_candles
from features.feature_builder import build_features, get_feature_columns
from features.labeler import add_labels
from models.trainer import time_series_split
from backtest.engine import run_backtest


def generate_html_chart(instrument, df_test, trade_log, equity_curve, results, output_path):
    """Generate interactive HTML chart."""
    timestamps = df_test["timestamp"].dt.strftime("%Y-%m-%d %H:%M").tolist()
    prices = df_test["close"].tolist()

    # Monthly breakdown
    monthly = {}
    for t in trade_log:
        month = str(t["entry_time"])[:7]
        if month not in monthly:
            monthly[month] = {"trades": 0, "wins": 0, "pnl": 0}
        monthly[month]["trades"] += 1
        monthly[month]["pnl"] += t["pnl"]
        if t["pnl"] > 0:
            monthly[month]["wins"] += 1

    monthly_rows = ""
    for month, data in sorted(monthly.items()):
        wr = data["wins"] / data["trades"] * 100 if data["trades"] > 0 else 0
        pnl_color = "#00e676" if data["pnl"] >= 0 else "#ff5252"
        monthly_rows += f"""
        <tr>
            <td>{month}</td>
            <td>{data['trades']}</td>
            <td>{wr:.0f}%</td>
            <td style="color:{pnl_color}">Rs {data['pnl']:,.0f}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{instrument} Backtest 2026</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Segoe UI', system-ui, sans-serif;
            background: #0a0e17;
            color: #e0e0e0;
            padding: 20px;
        }}
        .header {{ text-align: center; margin-bottom: 30px; }}
        .header h1 {{
            font-size: 32px;
            background: linear-gradient(135deg, #00d4ff, #7b2ff7);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 5px;
        }}
        .header .subtitle {{ color: #888; font-size: 14px; }}
        .header .date-range {{
            color: #00d4ff; font-size: 13px;
            margin-top: 8px;
            padding: 5px 16px;
            border: 1px solid #2a2f3e;
            border-radius: 20px;
            display: inline-block;
        }}
        .metrics {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(155px, 1fr));
            gap: 12px;
            margin-bottom: 25px;
        }}
        .metric-card {{
            background: linear-gradient(135deg, #1a1f2e, #141824);
            border: 1px solid #2a2f3e;
            border-radius: 12px;
            padding: 18px;
            text-align: center;
        }}
        .metric-card .value {{ font-size: 26px; font-weight: 700; }}
        .metric-card .label {{
            font-size: 11px; color: #888;
            text-transform: uppercase; letter-spacing: 1px; margin-top: 4px;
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
        .chart-title {{ font-size: 15px; font-weight: 600; margin-bottom: 12px; color: #ccc; }}
        .grid-2 {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 20px;
        }}
        table {{ width: 100%; border-collapse: collapse; }}
        th, td {{
            padding: 10px 14px; text-align: left;
            border-bottom: 1px solid #1e2235; font-size: 13px;
        }}
        th {{
            background: #1a1f2e; color: #888;
            text-transform: uppercase; font-size: 11px; letter-spacing: 1px;
        }}
        tr:hover {{ background: #1a1f2e; }}
        @media (max-width: 768px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
    </style>
</head>
<body>
    <div class="header">
        <h1>{instrument} Backtest</h1>
        <div class="subtitle">XGBoost | 71 Features | 5-min Candles | 2026</div>
        <div class="date-range">Jan 2026 - May 2026</div>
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
        <div class="chart-title">{instrument} Price Chart</div>
        <canvas id="priceChart" height="300"></canvas>
    </div>

    <div class="chart-container">
        <div class="chart-title">Equity Curve</div>
        <canvas id="equityChart" height="200"></canvas>
    </div>

    <div class="grid-2">
        <div class="chart-container">
            <div class="chart-title">Monthly Breakdown</div>
            <table>
                <thead><tr><th>Month</th><th>Trades</th><th>Win Rate</th><th>PnL</th></tr></thead>
                <tbody>{monthly_rows}</tbody>
            </table>
        </div>
        <div class="chart-container">
            <div class="chart-title">Recent Trades</div>
            <table>
                <thead><tr><th>Time</th><th>Dir</th><th>Entry</th><th>Exit</th><th>PnL</th></tr></thead>
                <tbody>
                    {"".join(f'<tr><td>{str(t["entry_time"])[5:16]}</td><td style="color:{"#00e676" if t["direction"]=="LONG" else "#ff5252"}">{t["direction"]}</td><td>{t["entry_price"]:.2f}</td><td>{t["exit_price"]:.2f}</td><td class="{"positive" if t["pnl"]>0 else "negative"}">Rs {t["pnl"]:,.0f}</td></tr>' for t in trade_log[-25:])}
                </tbody>
            </table>
        </div>
    </div>

    <script>
        const timestamps = {timestamps};
        const prices = {[round(p,2) for p in prices]};
        const eqData = {[round(e,0) for e in equity_curve]};

        const step = Math.max(1, Math.floor(timestamps.length / 1500));
        const ts_sub = timestamps.filter((_, i) => i % step === 0);
        const pr_sub = prices.filter((_, i) => i % step === 0);

        new Chart(document.getElementById('priceChart'), {{
            type: 'line',
            data: {{
                labels: ts_sub,
                datasets: [{{
                    label: '{instrument}',
                    data: pr_sub,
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
                    x: {{ ticks: {{ color: '#555', maxTicksLimit: 12, maxRotation: 45 }}, grid: {{ color: '#1e2235' }} }},
                    y: {{ ticks: {{ color: '#888' }}, grid: {{ color: '#1e2235' }} }}
                }}
            }}
        }});

        const eqStep = Math.max(1, Math.floor(eqData.length / 1000));
        const eq_sub = eqData.filter((_, i) => i % eqStep === 0);
        const isProfit = eq_sub[eq_sub.length-1] >= eq_sub[0];

        new Chart(document.getElementById('equityChart'), {{
            type: 'line',
            data: {{
                labels: Array.from({{length: eq_sub.length}}, (_, i) => ''),
                datasets: [{{
                    label: 'Equity (Rs)',
                    data: eq_sub,
                    borderColor: isProfit ? '#00e676' : '#ff5252',
                    borderWidth: 1.5,
                    pointRadius: 0,
                    fill: true,
                    backgroundColor: isProfit ? 'rgba(0,230,118,0.08)' : 'rgba(255,82,82,0.08)',
                    tension: 0.1
                }}]
            }},
            options: {{
                responsive: true,
                plugins: {{ legend: {{ labels: {{ color: '#888' }} }} }},
                scales: {{
                    x: {{ display: false }},
                    y: {{ ticks: {{ color: '#888' }}, grid: {{ color: '#1e2235' }} }}
                }}
            }}
        }});
    </script>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  Chart saved to {output_path}")


def main():
    # Get instrument from command line
    instrument = sys.argv[1].upper() if len(sys.argv) > 1 else "ICICIBANK"
    preset = get_preset(instrument)

    settings = load_settings()
    price = preset["typical_price"]

    print("=" * 60)
    print(f"  {instrument} BACKTEST -- 2026")
    print(f"  {preset['description']} | ~Rs {price:,.0f}")
    print("=" * 60)

    # Step 1: Generate data
    print(f"\n[1/4] Generating {instrument} 5-min candle data...")
    df = generate_synthetic_candles(
        n_bars=15000, pair=instrument,
        start_price=price, volatility=0.00025, seed=42
    )

    # Re-stamp to 2026
    new_ts = []
    current = datetime(2026, 1, 1, 9, 15, 0)
    while len(new_ts) < len(df):
        if current.weekday() < 5 and 9 <= current.hour < 16:
            new_ts.append(current)
        current += timedelta(minutes=5)
        if current.hour >= 16:
            current = current.replace(hour=9, minute=15) + timedelta(days=1)
        while current.weekday() >= 5:
            current += timedelta(days=1)
    df["timestamp"] = new_ts[:len(df)]

    print(f"  Date: {df['timestamp'].iloc[0].date()} -> {df['timestamp'].iloc[-1].date()}")
    print(f"  Bars: {len(df)}")
    print(f"  Price: Rs {df['close'].min():.2f} - Rs {df['close'].max():.2f}")

    # Step 2: Features
    print(f"\n[2/4] Building 71 features + patterns...")
    df = build_features(df, settings)
    df = add_labels(df, settings)
    print(f"  Samples: {len(df)} (UP: {(df['label']==1).sum()}, DOWN: {(df['label']==0).sum()})")

    # Step 3: Train
    print(f"\n[3/4] Training XGBoost on {instrument}...")
    feature_cols = get_feature_columns(settings)
    train_df, val_df, test_df = time_series_split(df, settings)

    X_train = train_df[feature_cols].values
    y_train = train_df["label"].values
    X_val = val_df[feature_cols].values
    y_val = val_df["label"].values
    X_test = test_df[feature_cols].values
    y_test = test_df["label"].values

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_v = scaler.transform(X_val)
    X_te = scaler.transform(X_test)

    model = XGBClassifier(
        n_estimators=800, learning_rate=0.02, max_depth=8,
        subsample=0.6, colsample_bytree=0.6, min_child_weight=5,
        reg_alpha=0.05, reg_lambda=0.05,
        random_state=42, eval_metric="logloss", verbosity=0,
    )
    model.fit(X_tr, y_train)

    val_acc = accuracy_score(y_val, model.predict(X_v))
    test_acc = accuracy_score(y_test, model.predict(X_te))
    print(f"  Val accuracy:  {val_acc:.1%}")
    print(f"  Test accuracy: {test_acc:.1%}")
    print(classification_report(y_test, model.predict(X_te), target_names=["DOWN", "UP"]))

    # Step 4: Backtest
    print(f"[4/4] Running backtest on {instrument}...")

    class Predictor:
        def __init__(self, model, scaler):
            self.model = model
            self.scaler = scaler
        def predict_proba(self, X):
            return self.model.predict_proba(self.scaler.transform(X))

    predictor = Predictor(model, scaler)
    results = run_backtest(test_df, predictor, settings)

    # Chart
    print(f"\nGenerating {instrument} chart...")
    os.makedirs("data", exist_ok=True)
    output_file = f"data/backtest_{instrument.lower()}.html"
    generate_html_chart(
        instrument, test_df, results["trade_log"],
        results["equity_curve"], results, output_file
    )

    print(f"\n{'='*60}")
    print(f"  Test: {test_df['timestamp'].iloc[0].date()} -> {test_df['timestamp'].iloc[-1].date()}")
    print(f"  Open {output_file} in your browser!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
