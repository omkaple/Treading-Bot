"""
Trading Dashboard Generator
============================
Generates a multi-page HTML dashboard with navigation:
  - Signals: Current trade signals with RR
  - Past History: Trade log with actual vs predicted accuracy

Usage:
    python scripts/dashboard.py ICICIBANK
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from xgboost import XGBClassifier

from config import load_settings
from config.instruments import get_preset
from data_pipeline.synthetic import generate_synthetic_candles
from features.feature_builder import build_features, get_feature_columns
from features.labeler import add_labels
from models.trainer import time_series_split
from backtest.engine import run_backtest


# ============================================================
# Shared CSS + Nav for all pages
# ============================================================
def get_shared_head(instrument, active_page):
    nav_items = [
        ("signals", f"signals_{instrument.lower()}.html", "Signals"),
        ("history", f"history_{instrument.lower()}.html", "Past History"),
    ]
    nav_html = ""
    for pid, href, label in nav_items:
        cls = "active" if pid == active_page else ""
        nav_html += f'<a href="{href}" class="nav-link {cls}">{label}</a>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{instrument} Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:'Segoe UI',system-ui,sans-serif;background:#0a0e17;color:#e0e0e0;min-height:100vh}}
.topbar{{background:#0f1320;border-bottom:1px solid #1e2235;padding:0 24px;display:flex;align-items:center;justify-content:space-between;height:56px;position:sticky;top:0;z-index:100}}
.topbar .logo{{font-size:20px;font-weight:800;background:linear-gradient(135deg,#00d4ff,#7b2ff7);-webkit-background-clip:text;-webkit-text-fill-color:transparent}}
.topbar .inst-badge{{background:#141824;border:1px solid #2a2f3e;padding:4px 14px;border-radius:20px;font-size:12px;color:#00d4ff;font-weight:600}}
nav{{display:flex;gap:4px}}
.nav-link{{padding:8px 20px;border-radius:8px;text-decoration:none;color:#888;font-size:13px;font-weight:600;transition:all .2s}}
.nav-link:hover{{color:#e0e0e0;background:#1a1f2e}}
.nav-link.active{{color:#00d4ff;background:rgba(0,212,255,.1);border:1px solid rgba(0,212,255,.2)}}
.container{{max-width:1400px;margin:0 auto;padding:24px}}
.section-title{{font-size:20px;font-weight:700;margin-bottom:16px;color:#ccc}}
.card{{background:#141824;border:1px solid #2a2f3e;border-radius:12px;padding:20px;margin-bottom:20px}}
.metrics-row{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px;margin-bottom:24px}}
.metric{{background:#141824;border:1px solid #2a2f3e;border-radius:12px;padding:16px;text-align:center}}
.metric .val{{font-size:24px;font-weight:700}}
.metric .lbl{{font-size:10px;color:#666;text-transform:uppercase;letter-spacing:1.2px;margin-top:4px}}
.green{{color:#00e676}}.red{{color:#ff5252}}.cyan{{color:#00d4ff}}.orange{{color:#ffab00}}
table{{width:100%;border-collapse:collapse}}
th{{background:#1a1f2e;padding:10px 12px;text-align:left;font-size:10px;text-transform:uppercase;letter-spacing:1px;color:#666}}
td{{padding:10px 12px;border-bottom:1px solid #1e2235;font-size:13px}}
tr:hover{{background:rgba(0,212,255,.03)}}
.badge{{display:inline-block;padding:2px 10px;border-radius:12px;font-size:11px;font-weight:600}}
.badge-buy{{background:rgba(0,230,118,.12);color:#00e676;border:1px solid rgba(0,230,118,.25)}}
.badge-sell{{background:rgba(255,82,82,.12);color:#ff5252;border:1px solid rgba(255,82,82,.25)}}
.badge-correct{{background:rgba(0,230,118,.12);color:#00e676}}
.badge-wrong{{background:rgba(255,82,82,.12);color:#ff5252}}
.grid-2{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}
.signal-card{{background:#141824;border:2px solid #2a2f3e;border-radius:14px;padding:20px;transition:transform .2s}}
.signal-card:hover{{transform:translateY(-2px);box-shadow:0 6px 24px rgba(0,0,0,.3)}}
.signal-dir{{font-size:32px;font-weight:800;margin:8px 0 14px}}
.price-grid{{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:14px}}
.price-box{{background:rgba(255,255,255,.03);border-radius:8px;padding:10px 12px}}
.price-box .plbl{{font-size:9px;color:#555;text-transform:uppercase;letter-spacing:1px}}
.price-box .pval{{font-size:16px;font-weight:700;margin-top:2px}}
.rr-bar{{display:flex;border-radius:6px;overflow:hidden;height:28px;margin:8px 0}}
.rr-risk{{background:linear-gradient(90deg,#ff5252,#ff1744);display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:600;color:#fff}}
.rr-reward{{background:linear-gradient(90deg,#00c853,#00e676);display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:600;color:#fff}}
.indicators{{display:flex;gap:6px;flex-wrap:wrap;margin-top:10px}}
.ind{{background:rgba(0,212,255,.06);border:1px solid rgba(0,212,255,.12);padding:3px 10px;border-radius:16px;font-size:10px;color:#00d4ff}}
canvas{{max-height:300px}}
@media(max-width:768px){{.grid-2{{grid-template-columns:1fr}}.price-grid{{grid-template-columns:1fr}}}}
</style>
</head>
<body>
<div class="topbar">
    <div class="logo">AlgoTrader</div>
    <nav>{nav_html}</nav>
    <div class="inst-badge">{instrument} | 1:3 RR</div>
</div>
<div class="container">
"""


def get_footer():
    return "</div></body></html>"


# ============================================================
# Page 1: Signals
# ============================================================
def generate_signals_page(signals, instrument, preset, output_path):
    html = get_shared_head(instrument, "signals")

    # Info bar
    html += f"""
    <div class="metrics-row">
        <div class="metric"><div class="val cyan">{instrument}</div><div class="lbl">Instrument</div></div>
        <div class="metric"><div class="val">{preset['asset_class'].upper()}</div><div class="lbl">Asset Class</div></div>
        <div class="metric"><div class="val">Delta Exchange</div><div class="lbl">Exchange</div></div>
        <div class="metric"><div class="val green">1:3</div><div class="lbl">Risk:Reward</div></div>
        <div class="metric"><div class="val cyan">{datetime.now().strftime("%H:%M")}</div><div class="lbl">Updated</div></div>
    </div>
    <div class="section-title">Latest Trade Signals</div>
    <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(380px,1fr));gap:16px;margin-bottom:24px">
    """
    for s in signals:
        dc = "#00e676" if s["direction"]=="BUY" else "#ff5252" if s["direction"]=="SELL" else "#888"
        di = "&#9650;" if s["direction"]=="BUY" else "&#9660;" if s["direction"]=="SELL" else "&#9644;"
        db = "rgba(0,230,118,.08)" if s["direction"]=="BUY" else "rgba(255,82,82,.08)" if s["direction"]=="SELL" else "rgba(136,136,136,.05)"
        cc = "#00e676" if s["confidence"]>=70 else "#ffab00"
        risk_w, rew_w = 25, min(75, 25*s["rr_ratio"])
        html += f"""
        <div class="signal-card" style="border-color:{dc}40;background:{db}">
            <div style="display:flex;justify-content:space-between;font-size:12px;color:#666">
                <span>{s["timestamp"]}</span><span style="color:{cc}">{s["confidence"]:.0f}% conf</span>
            </div>
            <div class="signal-dir" style="color:{dc}">{di} {s["direction"]}</div>
            <div class="price-grid">
                <div class="price-box"><div class="plbl">Current Price</div><div class="pval">${s["current_price"]:,.2f}</div></div>
                <div class="price-box"><div class="plbl">Stop Loss</div><div class="pval red">${s["stop_loss"]:,.2f}</div></div>
                <div class="price-box"><div class="plbl">Take Profit</div><div class="pval green">${s["take_profit"]:,.2f}</div></div>
                <div class="price-box"><div class="plbl">ATR</div><div class="pval cyan">${s["atr"]:,.2f}</div></div>
            </div>
            <div style="font-size:12px;color:#aaa;margin-bottom:4px">Risk : Reward = 1 : {s["rr_ratio"]:.0f}</div>
            <div class="rr-bar">
                <div class="rr-risk" style="width:{risk_w}%">${s["risk_amount"]:,.0f}</div>
                <div class="rr-reward" style="width:{rew_w}%">${s["reward_amount"]:,.0f}</div>
            </div>
            <div class="indicators">
                <span class="ind">RSI: {s["rsi"]:.0f}</span>
                <span class="ind">MACD: {s["macd"]}</span>
                <span class="ind">{s["trend"]}</span>
                <span class="ind">BB: {s["bb_position"]}</span>
            </div>
        </div>"""
    html += "</div>"
    html += get_footer()
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


# ============================================================
# Page 2: Past History
# ============================================================
def generate_history_page(trade_log, predictions_df, instrument, preset, accuracy, output_path):
    html = get_shared_head(instrument, "history")

    n = len(trade_log)
    wins = sum(1 for t in trade_log if t["pnl"] > 0)
    losses = n - wins
    win_rate = wins/n*100 if n else 0
    total_pnl = sum(t["pnl"] for t in trade_log)
    avg_pnl = total_pnl/n if n else 0
    tp_exits = sum(1 for t in trade_log if t.get("exit_reason")=="TP")
    sl_exits = sum(1 for t in trade_log if t.get("exit_reason")=="SL")

    # Prediction accuracy from predictions_df
    pred_acc = accuracy * 100
    correct = int(len(predictions_df) * accuracy)
    wrong = len(predictions_df) - correct

    html += f"""
    <div class="section-title">Past History & Accuracy Tracker</div>
    <div class="metrics-row">
        <div class="metric"><div class="val cyan">{pred_acc:.1f}%</div><div class="lbl">Model Accuracy</div></div>
        <div class="metric"><div class="val green">{correct}</div><div class="lbl">Correct Predictions</div></div>
        <div class="metric"><div class="val red">{wrong}</div><div class="lbl">Wrong Predictions</div></div>
        <div class="metric"><div class="val green">{win_rate:.1f}%</div><div class="lbl">Trade Win Rate</div></div>
        <div class="metric"><div class="val cyan">{n}</div><div class="lbl">Total Trades</div></div>
        <div class="metric"><div class="val {'green' if total_pnl>=0 else 'red'}">${total_pnl:,.0f}</div><div class="lbl">Total PnL</div></div>
    </div>

    <div class="grid-2">
        <div class="card">
            <div class="section-title" style="font-size:15px">Actual vs Predicted</div>
            <canvas id="accChart" height="220"></canvas>
        </div>
        <div class="card">
            <div class="section-title" style="font-size:15px">Exit Reasons</div>
            <canvas id="exitChart" height="220"></canvas>
        </div>
    </div>

    <div class="card">
        <div class="section-title" style="font-size:15px">Prediction Accuracy by Direction</div>
        <canvas id="dirChart" height="160"></canvas>
    </div>
    """

    # Build predictions comparison table
    html += """
    <div class="card" style="margin-top:20px">
        <div class="section-title" style="font-size:15px">Prediction vs Actual (Sample)</div>
        <div style="overflow-x:auto">
        <table>
            <thead><tr>
                <th>Time</th><th>Price</th><th>Predicted</th><th>Actual Move</th>
                <th>Result</th><th>Confidence</th>
            </tr></thead><tbody>
    """
    # Show last 50 predictions
    sample = predictions_df.tail(50).iloc[::-1]
    for _, row in sample.iterrows():
        pred_dir = "UP" if row["pred"] == 1 else "DOWN"
        actual_dir = "UP" if row["actual"] == 1 else "DOWN"
        is_correct = pred_dir == actual_dir
        result_badge = '<span class="badge badge-correct">&#10003; Correct</span>' if is_correct else '<span class="badge badge-wrong">&#10007; Wrong</span>'
        pred_badge = f'<span class="badge badge-buy">{pred_dir}</span>' if pred_dir=="UP" else f'<span class="badge badge-sell">{pred_dir}</span>'
        actual_badge = f'<span class="badge badge-buy">{actual_dir}</span>' if actual_dir=="UP" else f'<span class="badge badge-sell">{actual_dir}</span>'
        html += f"""<tr>
            <td>{str(row['timestamp'])[:16]}</td>
            <td>${row['close']:,.2f}</td>
            <td>{pred_badge}</td>
            <td>{actual_badge}</td>
            <td>{result_badge}</td>
            <td>{row['confidence']:.0f}%</td>
        </tr>"""

    html += "</tbody></table></div></div>"

    # Trade log table
    html += """
    <div class="card" style="margin-top:20px">
        <div class="section-title" style="font-size:15px">Trade Log</div>
        <div style="overflow-x:auto">
        <table>
            <thead><tr>
                <th>Entry Time</th><th>Direction</th><th>Entry</th><th>SL</th><th>TP</th>
                <th>Exit</th><th>Exit Reason</th><th>PnL</th><th>Bars</th>
            </tr></thead><tbody>
    """
    for t in reversed(trade_log[-80:]):
        pnl_cls = "green" if t["pnl"]>0 else "red"
        dir_badge = f'<span class="badge badge-buy">LONG</span>' if t["direction"]=="LONG" else f'<span class="badge badge-sell">SHORT</span>'
        reason = t.get("exit_reason","")
        reason_cls = "green" if reason=="TP" else "red" if reason=="SL" else "orange"
        html += f"""<tr>
            <td>{str(t['entry_time'])[:16]}</td>
            <td>{dir_badge}</td>
            <td>${t['entry_price']:,.2f}</td>
            <td class="red">${t.get('stop_loss', t['entry_price']):,.2f}</td>
            <td class="green">${t.get('take_profit', t['exit_price']):,.2f}</td>
            <td>${t['exit_price']:,.2f}</td>
            <td><span class="{reason_cls}" style="font-weight:600">{reason}</span></td>
            <td class="{pnl_cls}" style="font-weight:700">${t['pnl']:,.0f}</td>
            <td>{t['bars_held']}</td>
        </tr>"""

    html += "</tbody></table></div></div>"

    # Charts JS
    up_correct = int(len(predictions_df[(predictions_df["pred"]==1)&(predictions_df["actual"]==1)]))
    up_wrong = int(len(predictions_df[(predictions_df["pred"]==1)&(predictions_df["actual"]==0)]))
    down_correct = int(len(predictions_df[(predictions_df["pred"]==0)&(predictions_df["actual"]==0)]))
    down_wrong = int(len(predictions_df[(predictions_df["pred"]==0)&(predictions_df["actual"]==1)]))
    hold_exits = sum(1 for t in trade_log if t.get("exit_reason")=="MAX_HOLD")

    html += f"""
    <script>
    new Chart(document.getElementById('accChart'),{{type:'doughnut',data:{{
        labels:['Correct','Wrong'],
        datasets:[{{data:[{correct},{wrong}],backgroundColor:['#00e676','#ff5252'],borderWidth:0}}]
    }},options:{{plugins:{{legend:{{labels:{{color:'#888'}}}}}}}}}});

    new Chart(document.getElementById('exitChart'),{{type:'doughnut',data:{{
        labels:['Take Profit','Stop Loss','Max Hold'],
        datasets:[{{data:[{tp_exits},{sl_exits},{hold_exits}],backgroundColor:['#00e676','#ff5252','#ffab00'],borderWidth:0}}]
    }},options:{{plugins:{{legend:{{labels:{{color:'#888'}}}}}}}}}});

    new Chart(document.getElementById('dirChart'),{{type:'bar',data:{{
        labels:['UP Predicted','DOWN Predicted'],
        datasets:[
            {{label:'Correct',data:[{up_correct},{down_correct}],backgroundColor:'#00e676'}},
            {{label:'Wrong',data:[{up_wrong},{down_wrong}],backgroundColor:'#ff5252'}}
        ]
    }},options:{{responsive:true,plugins:{{legend:{{labels:{{color:'#888'}}}}}},scales:{{
        x:{{ticks:{{color:'#888'}},grid:{{color:'#1e2235'}}}},
        y:{{ticks:{{color:'#888'}},grid:{{color:'#1e2235'}}}}
    }}}}}});
    </script>
    """
    html += get_footer()
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


# ============================================================
# Main
# ============================================================
def main():
    instrument = sys.argv[1].upper() if len(sys.argv) > 1 else "BTCUSD"
    preset = get_preset(instrument)
    settings = load_settings()
    price = preset["typical_price"]

    print("=" * 60)
    print(f"  {instrument} DASHBOARD GENERATOR")
    print("=" * 60)

    # Generate data
    print("\n[1/5] Generating data...")
    df = generate_synthetic_candles(n_bars=15000, pair=instrument, start_price=price, volatility=0.0004, seed=42)
    # Crypto trades 24/7 — simple continuous timestamps ending at now
    now = datetime.now()
    start_time = now - timedelta(minutes=5 * len(df))
    new_ts = [start_time + timedelta(minutes=5 * i) for i in range(len(df))]
    df["timestamp"] = new_ts

    # Features
    print("[2/5] Building features...")
    df = build_features(df, settings)
    df = add_labels(df, settings)

    feature_cols = get_feature_columns(settings)
    train_df, val_df, test_df = time_series_split(df, settings)

    # Train
    print("[3/5] Training model...")
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train_df[feature_cols].values)
    model = XGBClassifier(n_estimators=800, learning_rate=0.02, max_depth=8,
        subsample=0.6, colsample_bytree=0.6, min_child_weight=5,
        random_state=42, eval_metric="logloss", verbosity=0)
    model.fit(X_tr, train_df["label"].values)

    X_te = scaler.transform(test_df[feature_cols].values)
    y_pred = model.predict(X_te)
    y_test = test_df["label"].values
    test_acc = accuracy_score(y_test, y_pred)
    print(f"  Test accuracy: {test_acc:.1%}")

    # Build predictions comparison dataframe
    probs_te = model.predict_proba(X_te)
    predictions_df = test_df[["timestamp", "close"]].copy()
    predictions_df["pred"] = y_pred
    predictions_df["actual"] = y_test
    predictions_df["confidence"] = np.max(probs_te, axis=1) * 100

    # Backtest
    print("[4/5] Running backtest...")
    class Predictor:
        def __init__(self, m, s): self.model, self.scaler = m, s
        def predict_proba(self, X): return self.model.predict_proba(self.scaler.transform(X))
    results = run_backtest(test_df, Predictor(model, scaler), settings)

    # Generate signals from latest bars
    print("[5/5] Generating dashboard pages...")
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
            "rsi": rsi, "macd": "Bullish" if macd_v>0 else "Bearish",
            "trend": "Uptrend" if cp>sma else "Downtrend",
            "bb_position": "Neutral",
        })

    active_sigs = [s for s in signals if s["direction"] in ("BUY","SELL")][-10:]
    active_sigs.sort(key=lambda x: x["timestamp"], reverse=True)

    os.makedirs("data", exist_ok=True)
    generate_signals_page(active_sigs, instrument, preset, f"data/signals_{instrument.lower()}.html")
    generate_history_page(results["trade_log"], predictions_df, instrument, preset, test_acc, f"data/history_{instrument.lower()}.html")

    print(f"\n  Signals: data/signals_{instrument.lower()}.html")
    print(f"  History: data/history_{instrument.lower()}.html")
    print("=" * 60)


if __name__ == "__main__":
    main()
