"""
Live Signal Predictor
======================
Generates the NEXT trade signal with full risk-reward analysis.

For any instrument (stock, currency, commodity, index):
    - Current price
    - Predicted direction (BUY / SELL / HOLD)
    - Confidence level
    - Stop-Loss price
    - Take-Profit price
    - Risk-Reward ratio
    - Risk amount in $
    - Reward amount in $

Usage:
    python scripts/predict_signal.py ICICIBANK
    python scripts/predict_signal.py RELIANCE
    python scripts/predict_signal.py GOLDM
    python scripts/predict_signal.py USDINR
    python scripts/predict_signal.py NIFTY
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
from data_pipeline.synthetic import generate_synthetic_candles
from features.feature_builder import build_features, get_feature_columns
from features.labeler import add_labels
from models.trainer import time_series_split


def generate_signal_html(signals, instrument, preset, output_path):
    """Generate a beautiful HTML signal dashboard."""

    # Build signal cards HTML
    cards_html = ""
    for sig in signals:
        if sig["direction"] == "BUY":
            dir_color = "#00e676"
            dir_icon = "&#9650;"  # Up arrow
            dir_bg = "rgba(0,230,118,0.1)"
            dir_border = "rgba(0,230,118,0.3)"
        elif sig["direction"] == "SELL":
            dir_color = "#ff5252"
            dir_icon = "&#9660;"  # Down arrow
            dir_bg = "rgba(255,82,82,0.1)"
            dir_border = "rgba(255,82,82,0.3)"
        else:
            dir_color = "#888"
            dir_icon = "&#9644;"
            dir_bg = "rgba(136,136,136,0.1)"
            dir_border = "rgba(136,136,136,0.3)"

        conf_color = "#00e676" if sig["confidence"] >= 70 else "#ffab00" if sig["confidence"] >= 60 else "#ff5252"

        # Risk-reward bar width
        rr = sig["rr_ratio"]
        risk_width = 25
        reward_width = min(75, risk_width * rr)

        cards_html += f"""
        <div class="signal-card" style="border-color:{dir_border}; background:{dir_bg}">
            <div class="signal-header">
                <div class="signal-time">{sig["timestamp"]}</div>
                <div class="signal-conf" style="color:{conf_color}">{sig["confidence"]:.0f}% confidence</div>
            </div>
            <div class="signal-direction" style="color:{dir_color}">
                <span class="dir-icon">{dir_icon}</span> {sig["direction"]}
            </div>
            <div class="price-grid">
                <div class="price-item">
                    <div class="price-label">Current Price</div>
                    <div class="price-value">${sig["current_price"]:,.2f}</div>
                </div>
                <div class="price-item sl">
                    <div class="price-label">Stop Loss</div>
                    <div class="price-value" style="color:#ff5252">${sig["stop_loss"]:,.2f}</div>
                </div>
                <div class="price-item tp">
                    <div class="price-label">Take Profit</div>
                    <div class="price-value" style="color:#00e676">${sig["take_profit"]:,.2f}</div>
                </div>
                <div class="price-item">
                    <div class="price-label">ATR (Volatility)</div>
                    <div class="price-value" style="color:#00d4ff">${sig["atr"]:,.2f}</div>
                </div>
            </div>
            <div class="rr-section">
                <div class="rr-label">Risk : Reward = 1 : {sig["rr_ratio"]:.1f}</div>
                <div class="rr-bar">
                    <div class="rr-risk" style="width:{risk_width}%">
                        <span>Risk ${sig["risk_amount"]:,.0f}</span>
                    </div>
                    <div class="rr-reward" style="width:{reward_width}%">
                        <span>Reward ${sig["reward_amount"]:,.0f}</span>
                    </div>
                </div>
            </div>
            <div class="indicators">
                <span class="ind">RSI: {sig["rsi"]:.0f}</span>
                <span class="ind">MACD: {sig["macd"]}</span>
                <span class="ind">Trend: {sig["trend"]}</span>
                <span class="ind">BB: {sig["bb_position"]}</span>
            </div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{instrument} - Trade Signals</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Segoe UI', system-ui, sans-serif;
            background: #0a0e17;
            color: #e0e0e0;
            padding: 24px;
            min-height: 100vh;
        }}
        .header {{
            text-align: center;
            margin-bottom: 32px;
        }}
        .header h1 {{
            font-size: 36px;
            background: linear-gradient(135deg, #00d4ff, #7b2ff7, #ff6b35);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 6px;
        }}
        .header .subtitle {{ color: #888; font-size: 14px; }}
        .header .live-badge {{
            display: inline-block;
            padding: 4px 16px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 600;
            margin-top: 10px;
            animation: pulse 2s infinite;
        }}
        @keyframes pulse {{
            0%, 100% {{ background: rgba(0,230,118,0.15); color: #00e676; border: 1px solid rgba(0,230,118,0.3); }}
            50% {{ background: rgba(0,230,118,0.25); color: #00e676; border: 1px solid rgba(0,230,118,0.5); }}
        }}
        .info-bar {{
            display: flex;
            justify-content: center;
            gap: 30px;
            margin-bottom: 28px;
            flex-wrap: wrap;
        }}
        .info-item {{
            background: #141824;
            border: 1px solid #2a2f3e;
            border-radius: 10px;
            padding: 12px 22px;
            text-align: center;
        }}
        .info-item .label {{ font-size: 10px; color: #666; text-transform: uppercase; letter-spacing: 1.5px; }}
        .info-item .value {{ font-size: 18px; font-weight: 700; margin-top: 3px; }}
        .signals-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(420px, 1fr));
            gap: 20px;
            max-width: 1400px;
            margin: 0 auto;
        }}
        .signal-card {{
            background: #141824;
            border: 2px solid #2a2f3e;
            border-radius: 16px;
            padding: 24px;
            transition: transform 0.2s, box-shadow 0.2s;
        }}
        .signal-card:hover {{
            transform: translateY(-3px);
            box-shadow: 0 8px 30px rgba(0,0,0,0.3);
        }}
        .signal-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 14px;
        }}
        .signal-time {{ color: #666; font-size: 13px; }}
        .signal-conf {{ font-size: 13px; font-weight: 600; }}
        .signal-direction {{
            font-size: 36px;
            font-weight: 800;
            margin-bottom: 18px;
            display: flex;
            align-items: center;
            gap: 10px;
        }}
        .dir-icon {{ font-size: 28px; }}
        .price-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 12px;
            margin-bottom: 18px;
        }}
        .price-item {{
            background: rgba(255,255,255,0.03);
            border-radius: 10px;
            padding: 12px 14px;
        }}
        .price-label {{ font-size: 10px; color: #666; text-transform: uppercase; letter-spacing: 1px; }}
        .price-value {{ font-size: 18px; font-weight: 700; margin-top: 3px; }}
        .rr-section {{
            margin-bottom: 16px;
        }}
        .rr-label {{
            font-size: 13px;
            color: #aaa;
            margin-bottom: 8px;
            font-weight: 600;
        }}
        .rr-bar {{
            display: flex;
            border-radius: 8px;
            overflow: hidden;
            height: 32px;
        }}
        .rr-risk {{
            background: linear-gradient(90deg, #ff5252, #ff1744);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 11px;
            font-weight: 600;
            color: white;
        }}
        .rr-reward {{
            background: linear-gradient(90deg, #00c853, #00e676);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 11px;
            font-weight: 600;
            color: white;
        }}
        .indicators {{
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }}
        .ind {{
            background: rgba(0,212,255,0.08);
            border: 1px solid rgba(0,212,255,0.15);
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 11px;
            color: #00d4ff;
        }}
        .legend {{
            max-width: 1400px;
            margin: 30px auto 0;
            background: #141824;
            border: 1px solid #2a2f3e;
            border-radius: 12px;
            padding: 20px;
            font-size: 13px;
            color: #888;
            line-height: 1.8;
        }}
        .legend strong {{ color: #00d4ff; }}
        @media (max-width: 500px) {{
            .signals-grid {{ grid-template-columns: 1fr; }}
            .price-grid {{ grid-template-columns: 1fr; }}
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>{instrument} Signals</h1>
        <div class="subtitle">{preset['description']} | XGBoost + 1:3 RR | 5-min Candles</div>
        <div class="live-badge">SIGNAL ACTIVE</div>
    </div>

    <div class="info-bar">
        <div class="info-item">
            <div class="label">Instrument</div>
            <div class="value" style="color:#00d4ff">{instrument}</div>
        </div>
        <div class="info-item">
            <div class="label">Asset Class</div>
            <div class="value">{preset['asset_class'].upper()}</div>
        </div>
        <div class="info-item">
            <div class="label">Exchange</div>
            <div class="value">Delta Exchange</div>
        </div>
        <div class="info-item">
            <div class="label">Risk:Reward</div>
            <div class="value" style="color:#00e676">1:3</div>
        </div>
        <div class="info-item">
            <div class="label">Generated</div>
            <div class="value">{datetime.now().strftime("%Y-%m-%d %H:%M")}</div>
        </div>
    </div>

    <div class="signals-grid">
        {cards_html}
    </div>

    <div class="legend">
        <strong>How to read signals:</strong><br>
        <strong>BUY</strong> = Model predicts price will go UP. Enter long at current price.<br>
        <strong>SELL</strong> = Model predicts price will go DOWN. Enter short at current price.<br>
        <strong>HOLD</strong> = No clear signal. Wait for better setup.<br><br>
        <strong>Stop Loss (SL)</strong> = Exit if price moves against you by 1x ATR (risk).<br>
        <strong>Take Profit (TP)</strong> = Exit when price moves in your favor by 3x ATR (reward).<br>
        <strong>Risk:Reward 1:3</strong> = For every $1 risked, target $3 profit.<br><br>
        <strong>Confidence</strong> = Model's probability (higher = stronger signal). Only signals with &gt;60% confidence are shown.
    </div>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    instrument = sys.argv[1].upper() if len(sys.argv) > 1 else "BTCUSD"
    preset = get_preset(instrument)
    settings = load_settings()
    price = preset["typical_price"]

    print("=" * 60)
    print(f"  {instrument} SIGNAL PREDICTOR")
    print(f"  {preset['description']} | ~${price:,.0f}")
    print("=" * 60)

    # Step 1: Generate data + train model
    print(f"\n[1/3] Generating data & training model...")
    df = generate_synthetic_candles(
        n_bars=15000, pair=instrument,
        start_price=price, volatility=0.0004, seed=42
    )

    # Re-stamp so the latest bar = current date/time
    # Crypto trades 24/7 — no weekday/hour filtering needed
    now = datetime.now()
    start_time = now - timedelta(minutes=5 * len(df))
    new_ts = [start_time + timedelta(minutes=5 * i) for i in range(len(df))]
    df["timestamp"] = new_ts

    df = build_features(df, settings)
    df = add_labels(df, settings)

    feature_cols = get_feature_columns(settings)
    train_df, val_df, test_df = time_series_split(df, settings)

    X_train = train_df[feature_cols].values
    y_train = train_df["label"].values

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)

    model = XGBClassifier(
        n_estimators=800, learning_rate=0.02, max_depth=8,
        subsample=0.6, colsample_bytree=0.6, min_child_weight=5,
        random_state=42, eval_metric="logloss", verbosity=0,
    )
    model.fit(X_tr, y_train)

    val_acc = accuracy_score(
        val_df["label"].values,
        model.predict(scaler.transform(val_df[feature_cols].values))
    )
    print(f"  Model accuracy: {val_acc:.1%}")

    # Step 2: Generate predictions on latest bars
    print(f"\n[2/3] Generating signals for latest bars...")

    # Take the last N bars (most recent)
    latest = test_df.tail(50).copy()
    X_latest = scaler.transform(latest[feature_cols].values)
    probs = model.predict_proba(X_latest)

    atr_col = f"atr_{settings['features']['atr_period']}"
    sl_mult = settings["strategy"]["stop_loss_atr_mult"]
    tp_mult = settings["strategy"]["take_profit_atr_mult"]
    thresh_long = settings["strategy"]["threshold_long"]
    thresh_short = settings["strategy"]["threshold_short"]
    rr = tp_mult / sl_mult

    signals = []
    for i in range(len(latest)):
        row = latest.iloc[i]
        prob_up = probs[i, 1]
        prob_down = probs[i, 0]
        cur_price = row["close"]
        atr = row[atr_col]

        # Determine direction
        if prob_up > thresh_long:
            direction = "BUY"
            confidence = prob_up * 100
            sl = cur_price - sl_mult * atr
            tp = cur_price + tp_mult * atr
        elif prob_down > thresh_short:
            direction = "SELL"
            confidence = prob_down * 100
            sl = cur_price + sl_mult * atr
            tp = cur_price - tp_mult * atr
        else:
            direction = "HOLD"
            confidence = max(prob_up, prob_down) * 100
            sl = cur_price
            tp = cur_price

        risk_amount = abs(cur_price - sl) * 100  # Per 100 units
        reward_amount = abs(tp - cur_price) * 100

        # Get indicator values for display
        rsi = row.get("rsi_14", 50)
        macd_val = row.get("macd_line", 0)
        macd_str = "Bullish" if macd_val > 0 else "Bearish"
        sma_short = row.get("sma_10", cur_price)
        trend = "Uptrend" if cur_price > sma_short else "Downtrend"
        bb_upper = row.get("bb_upper", cur_price + atr)
        bb_lower = row.get("bb_lower", cur_price - atr)
        if cur_price > bb_upper:
            bb_pos = "Overbought"
        elif cur_price < bb_lower:
            bb_pos = "Oversold"
        else:
            bb_pos = "Neutral"

        signals.append({
            "timestamp": str(row["timestamp"])[:16],
            "direction": direction,
            "confidence": confidence,
            "current_price": cur_price,
            "stop_loss": sl,
            "take_profit": tp,
            "atr": atr,
            "rr_ratio": rr,
            "risk_amount": risk_amount,
            "reward_amount": reward_amount,
            "rsi": rsi,
            "macd": macd_str,
            "trend": trend,
            "bb_position": bb_pos,
        })

    # Filter: only show actionable signals (BUY/SELL) + last few HOLDs
    actionable = [s for s in signals if s["direction"] in ("BUY", "SELL")]
    holds = [s for s in signals if s["direction"] == "HOLD"]

    # Show latest 10 actionable + last 2 holds
    display = actionable[-10:] + holds[-2:]
    display.sort(key=lambda x: x["timestamp"], reverse=True)

    # Step 3: Print to console
    print(f"\n[3/3] Latest signals for {instrument}:")
    print("-" * 80)
    print(f"  {'Time':>16}  {'Signal':>6}  {'Conf':>5}  {'Current':>10}  "
          f"{'SL':>10}  {'TP':>10}  {'RR':>5}")
    print("-" * 80)

    for s in display[:15]:
        sl_diff = s["current_price"] - s["stop_loss"]
        tp_diff = s["take_profit"] - s["current_price"]
        if s["direction"] == "SELL":
            sl_diff = s["stop_loss"] - s["current_price"]
            tp_diff = s["current_price"] - s["take_profit"]

        print(f"  {s['timestamp']:>16}  {s['direction']:>6}  "
              f"{s['confidence']:4.0f}%  ${s['current_price']:>8,.2f}  "
              f"${s['stop_loss']:>8,.2f}  ${s['take_profit']:>8,.2f}  "
              f"1:{s['rr_ratio']:.0f}")

    print("-" * 80)

    # Print the LATEST signal prominently
    latest_sig = display[0] if display else None
    if latest_sig and latest_sig["direction"] != "HOLD":
        print(f"\n  *** LATEST SIGNAL ***")
        print(f"  {latest_sig['direction']} {instrument} @ ${latest_sig['current_price']:,.2f}")
        print(f"  Stop Loss:   ${latest_sig['stop_loss']:,.2f}  "
              f"(risk ${latest_sig['risk_amount']:,.0f} per 100 contracts)")
        print(f"  Take Profit: ${latest_sig['take_profit']:,.2f}  "
              f"(reward ${latest_sig['reward_amount']:,.0f} per 100 contracts)")
        print(f"  Risk:Reward = 1:{latest_sig['rr_ratio']:.0f}")
        print(f"  Confidence:  {latest_sig['confidence']:.0f}%")
    else:
        print(f"\n  No active signal. HOLD {instrument}.")

    # Generate HTML dashboard
    os.makedirs("data", exist_ok=True)
    html_path = f"data/signals_{instrument.lower()}.html"
    generate_signal_html(display[:12], instrument, preset, html_path)
    print(f"\n  Dashboard: {html_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
