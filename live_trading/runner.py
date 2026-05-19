"""
Live Trading Runner
===================
Main loop that runs the trading bot in real-time (or demo mode).

Every poll_interval_seconds:
    1. Fetch latest candles from Delta Exchange India
    2. Compute features using the same pipeline as training
    3. Load trained model and predict 10-min direction
    4. Decide whether to open/close positions
    5. Execute via broker API (with risk guard checks)
    6. Log everything

SAFETY: Defaults to demo/paper trading. Will NOT place real orders
unless config/settings.yaml has live_mode: true.
"""

import time
import sys
import pandas as pd
from datetime import datetime, timezone

from config import load_settings, load_secrets
from live_trading.broker_api import DeltaClient
from live_trading.risk_guard import RiskGuard
from backtest.strategy import Strategy
from models.predict import load_model, predict_direction
from features.feature_builder import build_features
from data_pipeline.downloader import fetch_candles
from monitoring.logger import TradeLogger


def run_live(settings: dict = None):
    """
    Start the live trading loop.

    This function runs indefinitely (Ctrl+C to stop).
    """
    if settings is None:
        settings = load_settings()

    symbol = settings["instrument"]["name"]
    granularity = settings["data"]["granularity"]
    poll_interval = settings["live"]["poll_interval_seconds"]
    atr_col = f"atr_{settings['features']['atr_period']}"

    # ----- Safety banner -----
    is_live = settings["live"]["live_mode"]
    if is_live:
        print("=" * 60)
        print("  [WARNING]  LIVE TRADING MODE — REAL MONEY AT RISK  [WARNING]")
        print("=" * 60)
        confirm = input("Type 'YES' to confirm: ")
        if confirm != "YES":
            print("Aborted.")
            sys.exit(0)
    else:
        print("=" * 60)
        print("  [DEMO]  DEMO / PAPER TRADING MODE")
        print("  No real orders will be placed.")
        print("=" * 60)

    # ----- Initialise components -----
    client = DeltaClient(settings=settings)
    risk_guard = RiskGuard(settings=settings)
    strategy = Strategy(settings=settings)
    predictor = load_model()
    logger = TradeLogger(settings=settings)

    print(f"\nBot started. Polling every {poll_interval}s for {symbol} ({granularity}).")
    print("Press Ctrl+C to stop.\n")

    position = None  # Track our open position
    bars_held = 0

    try:
        while True:
            now = datetime.now(timezone.utc)
            print(f"\n--- {now.strftime('%Y-%m-%d %H:%M:%S UTC')} ---")

            # 1. Fetch latest candles from Delta Exchange
            try:
                candles_df = fetch_candles(symbol=symbol)
            except Exception as e:
                print(f"Candle fetch error: {e}. Waiting...")
                time.sleep(poll_interval)
                continue

            if len(candles_df) < 60:
                print(f"Not enough candles ({len(candles_df)}). Waiting...")
                time.sleep(poll_interval)
                continue

            df = candles_df.copy()

            # 2. Build features
            df = build_features(df, settings)
            if df.empty:
                print("Feature building returned empty. Waiting...")
                time.sleep(poll_interval)
                continue

            # 3. Predict on the latest bar
            latest = df.iloc[[-1]]  # Last row as DataFrame
            latest = predict_direction(predictor, latest, settings)
            row = latest.iloc[0]

            prob_up = row["prob_up"]
            prob_down = row["prob_down"]
            signal = row["signal"]
            price = row["close"]
            atr = row[atr_col]

            print(f"  Price: {price:.2f} | P(up): {prob_up:.3f} | P(down): {prob_down:.3f} | Signal: {signal}")

            # 4. Get account info
            wallet = client.get_wallet()
            equity = wallet.get("available", settings["risk"]["initial_equity"])
            risk_guard.set_equity(equity)
            open_positions = client.get_positions(symbol)
            n_open = len(open_positions)

            # 5. Check if we should close
            if position is not None:
                bars_held += 1
                should_close, exit_price, exit_reason = strategy.should_close(
                    current_price=price,
                    entry_price=position["entry_price"],
                    stop_loss=position["stop_loss"],
                    take_profit=position["take_profit"],
                    bars_held=bars_held,
                    direction=position["direction"],
                    high=row.get("high", price),
                    low=row.get("low", price),
                )
                if should_close:
                    print(f"  -> Closing position ({exit_reason})...")
                    if is_live:
                        client.close_position(symbol)
                    pnl = (exit_price - position["entry_price"]) * position["direction"]
                    risk_guard.record_trade_result(pnl)
                    logger.log_trade(
                        pair=symbol, direction=position["direction"],
                        entry_price=position["entry_price"], exit_price=exit_price,
                        pnl=pnl, signal=signal, prob_up=prob_up, prob_down=prob_down,
                    )
                    position = None
                    bars_held = 0

            # 6. Check if we should open
            if position is None and signal != 0:
                direction = signal  # 1 = long, -1 = short
                sl = strategy.get_stop_loss(price, atr, direction)
                tp = strategy.get_take_profit(price, atr, direction)
                sl_dist = abs(price - sl)
                risk_amount = equity * risk_guard.risk_per_trade

                allowed, reason = risk_guard.check_order(
                    equity=equity, risk_amount=risk_amount, n_open_trades=n_open,
                )

                if allowed:
                    size = int(risk_amount / sl_dist) if sl_dist > 0 else 0
                    side = "buy" if direction == 1 else "sell"

                    print(f"  -> Opening {side.upper()}: {size} contracts, SL={sl:.2f}, TP={tp:.2f}")
                    if is_live:
                        client.place_order(
                            size=size,
                            side=side,
                            symbol=symbol,
                            stop_loss=sl,
                            take_profit=tp,
                        )

                    position = {
                        "entry_price": price,
                        "direction": direction,
                        "stop_loss": sl,
                        "take_profit": tp,
                    }
                    bars_held = 0
                else:
                    print(f"  -> Order blocked: {reason}")

            time.sleep(poll_interval)

    except KeyboardInterrupt:
        print("\n\nBot stopped by user.")
        logger.flush()
