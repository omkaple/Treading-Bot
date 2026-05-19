"""
Full Pipeline — Live Delta Exchange Data
==========================================
Downloads real BTCUSD data from Delta Exchange, trains model,
runs backtest, and generates the dashboard with live results.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

from config import load_settings
from config.instruments import get_preset
from data_pipeline.downloader import fetch_candles_bulk, fetch_ticker
from features.feature_builder import build_features, get_feature_columns
from features.labeler import add_labels
from models.trainer import time_series_split
from backtest.engine import run_backtest


def main():
    settings = load_settings()
    instrument = settings["instrument"]["name"]
    preset = get_preset(instrument)

    print("=" * 60)
    print(f"  LIVE BTCUSD PIPELINE — Delta Exchange India")
    print("=" * 60)

    # ---- Step 1: Fetch live ticker ----
    print("\n[1/6] Fetching live ticker...")
    ticker = fetch_ticker(instrument)
    live_price = ticker.get("last_price", 0)
    print(f"  Live BTCUSD Price: ${live_price:,.2f}")

    # ---- Step 2: Download real candles ----
    print("\n[2/6] Downloading live candle data from Delta Exchange...")
    df = fetch_candles_bulk(symbol=instrument)

    if df.empty or len(df) < 200:
        print(f"  Only got {len(df)} candles. Need at least 200.")
        print("  Falling back to larger date range...")
        # Try fetching more data
        from_date = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        df = fetch_candles_bulk(symbol=instrument, from_date=from_date)

    if df.empty or len(df) < 100:
        print("  ERROR: Not enough candle data. Exiting.")
        return

    print(f"  Downloaded {len(df)} candles")
    print(f"  Date range: {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"  Latest close: ${df['close'].iloc[-1]:,.2f}")

    # ---- Step 3: Build features ----
    print("\n[3/6] Building features...")
    df = build_features(df, settings)
    print(f"  After features: {len(df)} rows, {df.shape[1]} columns")

    df = add_labels(df, settings)
    print(f"  After labeling: {len(df)} rows")

    if len(df) < 100:
        print("  ERROR: Not enough labeled data for training. Need more history.")
        return

    # ---- Step 4: Train model ----
    print("\n[4/6] Training ML model on live data...")
    feature_cols = get_feature_columns(settings)
    train_df, val_df, test_df = time_series_split(df, settings)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train_df[feature_cols].values)

    model = XGBClassifier(
        n_estimators=500, learning_rate=0.03, max_depth=6,
        subsample=0.7, colsample_bytree=0.7, min_child_weight=5,
        random_state=42, eval_metric="logloss", verbosity=0
    )
    model.fit(X_tr, train_df["label"].values)

    # Evaluate
    X_te = scaler.transform(test_df[feature_cols].values)
    y_pred = model.predict(X_te)
    y_test = test_df["label"].values
    test_acc = accuracy_score(y_test, y_pred)
    print(f"  Test accuracy: {test_acc:.1%}")
    print(f"  Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # ---- Step 5: Backtest ----
    print("\n[5/6] Running backtest on live data...")

    class Predictor:
        def __init__(self, m, s):
            self.model, self.scaler = m, s
        def predict_proba(self, X):
            return self.model.predict_proba(self.scaler.transform(X))

    results = run_backtest(test_df, Predictor(model, scaler), settings)

    # ---- Step 6: Generate Dashboard ----
    print("\n[6/6] Generating live dashboard...")

    # Build predictions DataFrame
    probs_te = model.predict_proba(X_te)
    predictions_df = test_df[["timestamp", "close"]].copy()
    predictions_df["pred"] = y_pred
    predictions_df["actual"] = y_test
    predictions_df["confidence"] = np.max(probs_te, axis=1) * 100

    # Generate signals from latest bars
    atr_col = f"atr_{settings['features']['atr_period']}"
    sl_m = settings["strategy"]["stop_loss_atr_mult"]
    tp_m = settings["strategy"]["take_profit_atr_mult"]
    tl = settings["strategy"]["threshold_long"]
    ts_ = settings["strategy"]["threshold_short"]
    rr = tp_m / sl_m

    latest = test_df.tail(40)
    X_lat = scaler.transform(latest[feature_cols].values)
    probs = model.predict_proba(X_lat)

    signals = []
    for i in range(len(latest)):
        row = latest.iloc[i]
        pu, pd_ = probs[i, 1], probs[i, 0]
        cp, atr = row["close"], row[atr_col]
        if pu > tl:
            d, c, sl, tp = "BUY", pu*100, cp-sl_m*atr, cp+tp_m*atr
        elif pd_ > ts_:
            d, c, sl, tp = "SELL", pd_*100, cp+sl_m*atr, cp-tp_m*atr
        else:
            d, c, sl, tp = "HOLD", max(pu,pd_)*100, cp, cp
        rsi = row.get("rsi_14", 50)
        macd_v = row.get("macd_line", 0)
        sma = row.get("sma_10", cp)
        signals.append({
            "timestamp": str(row["timestamp"])[:16], "direction": d, "confidence": c,
            "current_price": cp, "stop_loss": sl, "take_profit": tp, "atr": atr,
            "rr_ratio": rr, "risk_amount": abs(cp-sl)*100, "reward_amount": abs(tp-cp)*100,
            "rsi": rsi, "macd": "Bullish" if macd_v > 0 else "Bearish",
            "trend": "Uptrend" if cp > sma else "Downtrend",
            "bb_position": "Neutral",
        })

    active_sigs = [s for s in signals if s["direction"] in ("BUY", "SELL")][-10:]
    active_sigs.sort(key=lambda x: x["timestamp"], reverse=True)

    # Import the dashboard generator
    from scripts.dashboard import generate_signals_page, generate_history_page

    os.makedirs("data", exist_ok=True)
    generate_signals_page(active_sigs, instrument, preset, f"data/signals_{instrument.lower()}.html")
    generate_history_page(results["trade_log"], predictions_df, instrument, preset, test_acc, f"data/history_{instrument.lower()}.html")

    # Also generate a backtest chart
    generate_backtest_chart(results, predictions_df, test_df, instrument, live_price, test_acc)

    print(f"\n{'='*60}")
    print(f"  DASHBOARD READY!")
    print(f"{'='*60}")
    print(f"  Signals:  data/signals_{instrument.lower()}.html")
    print(f"  History:  data/history_{instrument.lower()}.html")
    print(f"  Backtest: data/backtest_chart.html")
    print(f"{'='*60}")


def generate_backtest_chart(results, predictions_df, test_df, instrument, live_price, accuracy):
    """Generate a comprehensive backtest results HTML page."""
    trade_log = results["trade_log"]
    equity_curve = results["equity_curve"]
    n = len(trade_log)
    wins = sum(1 for t in trade_log if t["pnl"] > 0)
    losses = n - wins
    win_rate = wins / n * 100 if n else 0
    total_pnl = sum(t["pnl"] for t in trade_log)
    avg_pnl = total_pnl / n if n else 0

    tp_exits = sum(1 for t in trade_log if t.get("exit_reason") == "TP")
    sl_exits = sum(1 for t in trade_log if t.get("exit_reason") == "SL")
    hold_exits = sum(1 for t in trade_log if t.get("exit_reason") == "MAX_HOLD")

    # Equity curve data for chart
    eq_sampled = equity_curve[::max(1, len(equity_curve)//200)]
    eq_labels = list(range(len(eq_sampled)))

    # PnL per trade
    pnls = [t["pnl"] for t in trade_log]
    cumulative_pnl = []
    running = 0
    for p in pnls:
        running += p
        cumulative_pnl.append(round(running, 2))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{instrument} — Live Backtest Results</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:'Segoe UI',system-ui,sans-serif;background:#0a0e17;color:#e0e0e0;min-height:100vh}}
.topbar{{background:#0f1320;border-bottom:1px solid #1e2235;padding:0 24px;display:flex;align-items:center;justify-content:space-between;height:60px;position:sticky;top:0;z-index:100}}
.topbar .logo{{font-size:22px;font-weight:800;background:linear-gradient(135deg,#00d4ff,#7b2ff7);-webkit-background-clip:text;-webkit-text-fill-color:transparent}}
.live-badge{{background:#ff1744;color:#fff;padding:4px 12px;border-radius:20px;font-size:11px;font-weight:700;animation:pulse 2s infinite}}
@keyframes pulse{{0%,100%{{opacity:1}}50%{{opacity:.6}}}}
nav{{display:flex;gap:4px}}
.nav-link{{padding:8px 20px;border-radius:8px;text-decoration:none;color:#888;font-size:13px;font-weight:600;transition:all .2s}}
.nav-link:hover{{color:#e0e0e0;background:#1a1f2e}}
.nav-link.active{{color:#00d4ff;background:rgba(0,212,255,.1);border:1px solid rgba(0,212,255,.2)}}
.container{{max-width:1400px;margin:0 auto;padding:24px}}
.hero{{text-align:center;padding:30px 0 20px}}
.hero h1{{font-size:28px;font-weight:800;margin-bottom:6px}}
.hero .sub{{color:#666;font-size:14px}}
.metrics-row{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:24px}}
.metric{{background:#141824;border:1px solid #2a2f3e;border-radius:12px;padding:18px;text-align:center;transition:transform .2s}}
.metric:hover{{transform:translateY(-2px);box-shadow:0 4px 20px rgba(0,0,0,.3)}}
.metric .val{{font-size:26px;font-weight:700}}
.metric .lbl{{font-size:10px;color:#666;text-transform:uppercase;letter-spacing:1.2px;margin-top:4px}}
.green{{color:#00e676}}.red{{color:#ff5252}}.cyan{{color:#00d4ff}}.orange{{color:#ffab00}}.purple{{color:#b388ff}}
.card{{background:#141824;border:1px solid #2a2f3e;border-radius:12px;padding:20px;margin-bottom:20px}}
.section-title{{font-size:16px;font-weight:700;margin-bottom:14px;color:#aaa}}
.grid-2{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}
.grid-3{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:20px}}
canvas{{max-height:300px}}
table{{width:100%;border-collapse:collapse}}
th{{background:#1a1f2e;padding:10px 12px;text-align:left;font-size:10px;text-transform:uppercase;letter-spacing:1px;color:#666}}
td{{padding:10px 12px;border-bottom:1px solid #1e2235;font-size:13px}}
tr:hover{{background:rgba(0,212,255,.03)}}
.badge{{display:inline-block;padding:2px 10px;border-radius:12px;font-size:11px;font-weight:600}}
.badge-buy{{background:rgba(0,230,118,.12);color:#00e676;border:1px solid rgba(0,230,118,.25)}}
.badge-sell{{background:rgba(255,82,82,.12);color:#ff5252;border:1px solid rgba(255,82,82,.25)}}
@media(max-width:768px){{.grid-2,.grid-3{{grid-template-columns:1fr}}.metrics-row{{grid-template-columns:repeat(3,1fr)}}}}
</style>
</head>
<body>
<div class="topbar">
    <div class="logo">AlgoTrader Pro</div>
    <nav>
        <a href="signals_{instrument.lower()}.html" class="nav-link">Signals</a>
        <a href="history_{instrument.lower()}.html" class="nav-link">History</a>
        <a href="backtest_chart.html" class="nav-link active">Backtest</a>
    </nav>
    <div class="live-badge">● LIVE DATA</div>
</div>
<div class="container">
    <div class="hero">
        <h1>{instrument} — Live Data Backtest</h1>
        <div class="sub">Real market data from Delta Exchange India | Paper Trading Mode | {datetime.now().strftime("%Y-%m-%d %H:%M IST")}</div>
    </div>

    <div class="metrics-row">
        <div class="metric"><div class="val cyan">${live_price:,.2f}</div><div class="lbl">Live Price</div></div>
        <div class="metric"><div class="val {'green' if results['total_return']>=0 else 'red'}">{results['total_return']:.2%}</div><div class="lbl">Total Return</div></div>
        <div class="metric"><div class="val {'green' if win_rate>=40 else 'red'}">{win_rate:.1f}%</div><div class="lbl">Win Rate</div></div>
        <div class="metric"><div class="val cyan">{n}</div><div class="lbl">Total Trades</div></div>
        <div class="metric"><div class="val purple">{accuracy:.1%}</div><div class="lbl">Model Accuracy</div></div>
        <div class="metric"><div class="val {'green' if total_pnl>=0 else 'red'}">Rs {total_pnl:,.0f}</div><div class="lbl">Total PnL</div></div>
        <div class="metric"><div class="val orange">{results.get('sharpe_ratio',0):.2f}</div><div class="lbl">Sharpe Ratio</div></div>
        <div class="metric"><div class="val red">{results.get('max_drawdown',0):.2%}</div><div class="lbl">Max Drawdown</div></div>
    </div>

    <div class="grid-2">
        <div class="card">
            <div class="section-title">Equity Curve</div>
            <canvas id="eqChart"></canvas>
        </div>
        <div class="card">
            <div class="section-title">Cumulative PnL (per trade)</div>
            <canvas id="pnlChart"></canvas>
        </div>
    </div>

    <div class="grid-3">
        <div class="card">
            <div class="section-title">Win/Loss</div>
            <canvas id="winChart"></canvas>
        </div>
        <div class="card">
            <div class="section-title">Exit Reasons</div>
            <canvas id="exitChart"></canvas>
        </div>
        <div class="card">
            <div class="section-title">Trade Metrics</div>
            <div style="padding:10px 0">
                <div style="display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid #1e2235">
                    <span style="color:#888">Avg Win</span><span class="green">Rs {results.get('avg_win',0):,.0f}</span>
                </div>
                <div style="display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid #1e2235">
                    <span style="color:#888">Avg Loss</span><span class="red">Rs {results.get('avg_loss',0):,.0f}</span>
                </div>
                <div style="display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid #1e2235">
                    <span style="color:#888">Profit Factor</span><span class="cyan">{results.get('profit_factor',0):.2f}</span>
                </div>
                <div style="display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid #1e2235">
                    <span style="color:#888">Expectancy</span><span class="{'green' if results.get('expectancy',0)>0 else 'red'}">Rs {results.get('expectancy',0):,.0f}</span>
                </div>
                <div style="display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid #1e2235">
                    <span style="color:#888">Risk:Reward</span><span class="purple">1:{results.get('rr_ratio',3):.0f}</span>
                </div>
                <div style="display:flex;justify-content:space-between;padding:8px 0">
                    <span style="color:#888">TP / SL / Hold</span><span>{tp_exits} / {sl_exits} / {hold_exits}</span>
                </div>
            </div>
        </div>
    </div>

    <div class="card">
        <div class="section-title">Trade Log (Last 50)</div>
        <div style="overflow-x:auto">
        <table>
            <thead><tr>
                <th>Entry</th><th>Dir</th><th>Entry $</th><th>SL</th><th>TP</th>
                <th>Exit $</th><th>Reason</th><th>PnL</th><th>Bars</th>
            </tr></thead><tbody>"""

    for t in reversed(trade_log[-50:]):
        pnl_cls = "green" if t["pnl"] > 0 else "red"
        dir_badge = '<span class="badge badge-buy">LONG</span>' if t["direction"] == "LONG" else '<span class="badge badge-sell">SHORT</span>'
        reason = t.get("exit_reason", "")
        reason_cls = "green" if reason == "TP" else "red" if reason == "SL" else "orange"
        html += f"""<tr>
            <td>{str(t['entry_time'])[:16]}</td>
            <td>{dir_badge}</td>
            <td>${t['entry_price']:,.2f}</td>
            <td class="red">${t.get('stop_loss', 0):,.2f}</td>
            <td class="green">${t.get('take_profit', 0):,.2f}</td>
            <td>${t['exit_price']:,.2f}</td>
            <td><span class="{reason_cls}" style="font-weight:600">{reason}</span></td>
            <td class="{pnl_cls}" style="font-weight:700">Rs {t['pnl']:,.0f}</td>
            <td>{t['bars_held']}</td>
        </tr>"""

    html += f"""</tbody></table></div></div>
</div>

<script>
const eqData = {eq_sampled};
new Chart(document.getElementById('eqChart'),{{type:'line',data:{{
    labels:{eq_labels},
    datasets:[{{label:'Equity',data:eqData,borderColor:'#00d4ff',backgroundColor:'rgba(0,212,255,0.08)',fill:true,borderWidth:2,pointRadius:0,tension:0.3}}]
}},options:{{responsive:true,plugins:{{legend:{{display:false}}}},scales:{{
    x:{{display:false}},y:{{ticks:{{color:'#888',callback:v=>'Rs '+v.toLocaleString()}},grid:{{color:'#1e2235'}}}}
}}}}}});

new Chart(document.getElementById('pnlChart'),{{type:'line',data:{{
    labels:{list(range(len(cumulative_pnl)))},
    datasets:[{{label:'Cumulative PnL',data:{cumulative_pnl},
        borderColor: {cumulative_pnl}[{cumulative_pnl}.length-1]>=0 ? '#00e676' : '#ff5252',
        backgroundColor: {cumulative_pnl}[{cumulative_pnl}.length-1]>=0 ? 'rgba(0,230,118,0.08)' : 'rgba(255,82,82,0.08)',
        fill:true,borderWidth:2,pointRadius:0,tension:0.3}}]
}},options:{{responsive:true,plugins:{{legend:{{display:false}}}},scales:{{
    x:{{display:false}},y:{{ticks:{{color:'#888',callback:v=>'Rs '+v.toLocaleString()}},grid:{{color:'#1e2235'}}}}
}}}}}});

new Chart(document.getElementById('winChart'),{{type:'doughnut',data:{{
    labels:['Wins ({wins})','Losses ({losses})'],
    datasets:[{{data:[{wins},{losses}],backgroundColor:['#00e676','#ff5252'],borderWidth:0}}]
}},options:{{plugins:{{legend:{{labels:{{color:'#888'}}}}}}}}}});

new Chart(document.getElementById('exitChart'),{{type:'doughnut',data:{{
    labels:['Take Profit ({tp_exits})','Stop Loss ({sl_exits})','Max Hold ({hold_exits})'],
    datasets:[{{data:[{tp_exits},{sl_exits},{hold_exits}],backgroundColor:['#00e676','#ff5252','#ffab00'],borderWidth:0}}]
}},options:{{plugins:{{legend:{{labels:{{color:'#888'}}}}}}}}}});
</script>
</body></html>"""

    with open("data/backtest_chart.html", "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  Backtest chart saved to data/backtest_chart.html")


if __name__ == "__main__":
    main()
