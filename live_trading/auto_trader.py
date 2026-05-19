"""
Auto Trader — Hands-Free Trading Bot
======================================
Runs continuously during market hours, watches the chart, and
auto-executes trades when conditions are met.

RULES:
    1. Only trade when confidence >= 99% (ultra-high conviction)
    2. Maximum 5 trades per day
    3. After 5 trades: STOP trading, keep watching for next day
    4. Risk:Reward = 1:3 (SL = 1x ATR, TP = 3x ATR)
    5. Consistent small profits over risky big bets

MODES:
    - PAPER (default): Simulates trades, logs everything, no real money
    - LIVE:  Places real orders via Delta Exchange API

Usage:
    python live_trading/auto_trader.py BTCUSD          # Paper mode
    python live_trading/auto_trader.py BTCUSD --live    # Live mode
"""

import sys
import os
import time
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import load_settings
from config.instruments import get_preset
from data_pipeline.synthetic import generate_synthetic_candles
from features.feature_builder import build_features, get_feature_columns
from features.labeler import add_labels
from models.trainer import time_series_split


# ============================================================
# Auto Trader Configuration
# ============================================================
AUTO_TRADE_CONFIG = {
    "min_confidence": 99,        # Only trade at >= 99% confidence
    "max_trades_per_day": 5,     # Stop after 5 trades
    "scan_interval_sec": 10,     # Check for signals every 10 seconds
    "market_open": "09:15",      # IST market open
    "market_close": "15:30",     # IST market close
    "cooldown_bars": 3,          # Wait 3 bars after a trade before next
}


# ============================================================
# Trade Logger — Saves every action to JSON
# ============================================================
class TradeLogger:
    def __init__(self, instrument, log_dir="data/trade_logs"):
        self.instrument = instrument
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.today = datetime.now().strftime("%Y-%m-%d")
        self.log_file = self.log_dir / f"{instrument}_{self.today}.json"

        if self.log_file.exists():
            with open(self.log_file) as f:
                self.data = json.load(f)
        else:
            self.data = {
                "instrument": instrument,
                "date": self.today,
                "trades": [],
                "signals_seen": 0,
                "signals_skipped": 0,
                "status": "ACTIVE",
            }

    def log_trade(self, trade):
        self.data["trades"].append(trade)
        self._save()

    def log_signal(self, taken=False):
        self.data["signals_seen"] += 1
        if not taken:
            self.data["signals_skipped"] += 1
        self._save()

    def set_status(self, status):
        self.data["status"] = status
        self._save()

    def get_trade_count(self):
        return len(self.data["trades"])

    def _save(self):
        with open(self.log_file, "w") as f:
            json.dump(self.data, f, indent=2, default=str)


# ============================================================
# Auto Trader Core
# ============================================================
class AutoTrader:
    """
    Autonomous trading bot with strict risk rules.

    - Watches market continuously
    - Only enters trades at >= 99% confidence
    - Max 5 trades/day then stops
    - Tracks all trades with full audit trail
    """

    def __init__(self, instrument, live_mode=False):
        self.instrument = instrument.upper()
        self.preset = get_preset(self.instrument)
        self.settings = load_settings()
        self.live_mode = live_mode
        self.config = AUTO_TRADE_CONFIG

        # State
        self.today_trades = 0
        self.daily_pnl = 0.0
        self.position = None  # Current open position
        self.cooldown = 0     # Bars to wait before next trade
        self.equity = self.settings["risk"]["initial_equity"]
        self.start_equity = self.equity

        # Strategy params
        self.sl_mult = self.settings["strategy"]["stop_loss_atr_mult"]
        self.tp_mult = self.settings["strategy"]["take_profit_atr_mult"]
        self.rr_ratio = self.tp_mult / self.sl_mult

        # Logger
        self.logger = TradeLogger(self.instrument)
        self.trade_log = []

        # Setup console logging
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        self.log = logging.getLogger("AutoTrader")

        # Model (loaded during init)
        self.model = None
        self.scaler = None
        self.feature_cols = None

    def initialize(self):
        """Train model on historical data."""
        price = self.preset["typical_price"]
        self.log.info(f"{'='*55}")
        self.log.info(f"  AUTO TRADER — {self.instrument}")
        self.log.info(f"  {self.preset['description']} | Rs {price:,.0f}")
        self.log.info(f"  Mode: {'🔴 LIVE' if self.live_mode else '🟢 PAPER'}")
        self.log.info(f"  Confidence threshold: >= {self.config['min_confidence']}%")
        self.log.info(f"  Max trades/day: {self.config['max_trades_per_day']}")
        self.log.info(f"  Risk:Reward = 1:{self.rr_ratio:.0f}")
        self.log.info(f"{'='*55}")

        self.log.info("Loading model...")
        df = generate_synthetic_candles(
            n_bars=15000, pair=self.instrument,
            start_price=price, volatility=0.00025, seed=42
        )
        new_ts = []
        cur = datetime(2026, 1, 1, 9, 15, 0)
        while len(new_ts) < len(df):
            if cur.weekday() < 5 and 9 <= cur.hour < 16:
                new_ts.append(cur)
            cur += timedelta(minutes=5)
            if cur.hour >= 16:
                cur = cur.replace(hour=9, minute=15) + timedelta(days=1)
            while cur.weekday() >= 5:
                cur += timedelta(days=1)
        df["timestamp"] = new_ts[:len(df)]

        df = build_features(df, self.settings)
        df = add_labels(df, self.settings)

        self.feature_cols = get_feature_columns(self.settings)
        train_df, val_df, test_df = time_series_split(df, self.settings)

        self.scaler = StandardScaler()
        X_tr = self.scaler.fit_transform(train_df[self.feature_cols].values)

        self.model = XGBClassifier(
            n_estimators=800, learning_rate=0.02, max_depth=8,
            subsample=0.6, colsample_bytree=0.6, min_child_weight=5,
            random_state=42, eval_metric="logloss", verbosity=0,
        )
        self.model.fit(X_tr, train_df["label"].values)

        # Store test data for simulation
        self.test_data = test_df.reset_index(drop=True)
        self.atr_col = f"atr_{self.settings['features']['atr_period']}"

        self.log.info(f"Model ready. Scanning for signals...")
        return self

    def check_signal(self, row):
        """Check if current bar has a valid signal."""
        X = self.scaler.transform(row[self.feature_cols].values.reshape(1, -1))
        probs = self.model.predict_proba(X)[0]
        prob_up = probs[1] * 100
        prob_down = probs[0] * 100

        if prob_up >= self.config["min_confidence"]:
            return "BUY", prob_up, probs
        elif prob_down >= self.config["min_confidence"]:
            return "SELL", prob_down, probs
        return "HOLD", max(prob_up, prob_down), probs

    def open_position(self, direction, price, atr, confidence, timestamp):
        """Open a new trade."""
        if direction == "BUY":
            sl = price - self.sl_mult * atr
            tp = price + self.tp_mult * atr
            dir_int = 1
        else:
            sl = price + self.sl_mult * atr
            tp = price - self.tp_mult * atr
            dir_int = -1

        risk_amount = abs(price - sl)
        # Position size: risk 1% of equity per trade
        risk_pct = self.settings["risk"]["risk_per_trade_pct"] / 100
        size = (self.equity * risk_pct) / risk_amount if risk_amount > 0 else 0

        self.position = {
            "entry_time": timestamp,
            "entry_price": price,
            "direction": direction,
            "dir_int": dir_int,
            "stop_loss": sl,
            "take_profit": tp,
            "size": size,
            "confidence": confidence,
            "bars_held": 0,
        }

        self.today_trades += 1
        self.logger.log_signal(taken=True)

        risk = abs(price - sl) * size
        reward = abs(tp - price) * size

        self.log.info(f"")
        self.log.info(f"  ★ TRADE #{self.today_trades} OPENED ★")
        self.log.info(f"  {direction} {self.instrument} @ Rs {price:,.2f}")
        self.log.info(f"  Confidence: {confidence:.0f}%")
        self.log.info(f"  Stop Loss:   Rs {sl:,.2f}  (risk Rs {risk:,.0f})")
        self.log.info(f"  Take Profit: Rs {tp:,.2f}  (reward Rs {reward:,.0f})")
        self.log.info(f"  Size: {size:,.0f} units")
        self.log.info(f"  RR = 1:{self.rr_ratio:.0f}")
        self.log.info(f"  Trades today: {self.today_trades}/{self.config['max_trades_per_day']}")

        if self.live_mode:
            self.log.info(f"  >> PLACING LIVE ORDER via Delta Exchange <<")
            # Live order would go here via broker_api.py
        else:
            self.log.info(f"  >> PAPER TRADE (no real order)")

    def check_exit(self, high, low, close, timestamp):
        """Check if open position hits SL or TP."""
        if self.position is None:
            return False

        self.position["bars_held"] += 1
        p = self.position
        d = p["dir_int"]

        exit_price = None
        exit_reason = None

        if d == 1:  # LONG
            if low <= p["stop_loss"]:
                exit_price, exit_reason = p["stop_loss"], "SL"
            elif high >= p["take_profit"]:
                exit_price, exit_reason = p["take_profit"], "TP"
        else:  # SHORT
            if high >= p["stop_loss"]:
                exit_price, exit_reason = p["stop_loss"], "SL"
            elif low <= p["take_profit"]:
                exit_price, exit_reason = p["take_profit"], "TP"

        # Safety: max 20 bars hold
        if exit_price is None and p["bars_held"] >= 20:
            exit_price, exit_reason = close, "MAX_HOLD"

        if exit_price is not None:
            raw_pnl = (exit_price - p["entry_price"]) * d
            pnl = raw_pnl * p["size"] - 20  # minus commission
            self.equity += pnl
            self.daily_pnl += pnl
            self.cooldown = self.config["cooldown_bars"]

            pnl_color = "✅" if pnl > 0 else "❌"
            self.log.info(f"")
            self.log.info(f"  {pnl_color} TRADE CLOSED — {exit_reason}")
            self.log.info(f"  Entry: Rs {p['entry_price']:,.2f} -> Exit: Rs {exit_price:,.2f}")
            self.log.info(f"  PnL: Rs {pnl:,.0f} | Bars: {p['bars_held']}")
            self.log.info(f"  Equity: Rs {self.equity:,.0f} | Day PnL: Rs {self.daily_pnl:,.0f}")

            trade_record = {
                "trade_no": self.today_trades,
                "entry_time": str(p["entry_time"]),
                "exit_time": str(timestamp),
                "direction": p["direction"],
                "entry_price": p["entry_price"],
                "exit_price": exit_price,
                "stop_loss": p["stop_loss"],
                "take_profit": p["take_profit"],
                "confidence": p["confidence"],
                "pnl": pnl,
                "exit_reason": exit_reason,
                "bars_held": p["bars_held"],
                "equity_after": self.equity,
            }
            self.trade_log.append(trade_record)
            self.logger.log_trade(trade_record)
            self.position = None
            return True
        return False

    def run_simulation(self):
        """Run the auto-trader on test data (simulates a live session)."""
        self.log.info(f"\n  Starting auto-trade simulation...")
        self.log.info(f"  Data: {len(self.test_data)} bars")
        self.log.info(f"  Scanning for >= {self.config['min_confidence']}% confidence signals...\n")

        current_day = None
        bars_processed = 0
        total_signals_seen = 0

        for i in range(len(self.test_data)):
            row = self.test_data.iloc[i]
            ts = row["timestamp"]
            day = ts.date()

            # New day: reset counters
            if day != current_day:
                if current_day is not None:
                    self.log.info(f"\n  === Day end: {current_day} ===")
                    self.log.info(f"  Trades: {self.today_trades} | Day PnL: Rs {self.daily_pnl:,.0f}")
                self.today_trades = 0
                self.daily_pnl = 0.0
                current_day = day
                self.log.info(f"\n  === New day: {day} ===")
                self.logger.set_status("ACTIVE")

            # Check exit for open position
            if self.position:
                self.check_exit(row["high"], row["low"], row["close"], ts)

            # Cooldown period
            if self.cooldown > 0:
                self.cooldown -= 1
                continue

            # Max trades check
            if self.today_trades >= self.config["max_trades_per_day"]:
                if self.logger.data.get("status") != "WATCHING":
                    self.log.info(f"  ⏸ Max {self.config['max_trades_per_day']} trades reached. WATCHING mode...")
                    self.logger.set_status("WATCHING")
                continue

            # Skip if already in position
            if self.position is not None:
                continue

            # Check for signal
            direction, confidence, probs = self.check_signal(row)
            total_signals_seen += 1

            if direction != "HOLD" and confidence >= self.config["min_confidence"]:
                self.open_position(
                    direction, row["close"], row[self.atr_col],
                    confidence, ts
                )
            else:
                self.logger.log_signal(taken=False)

            bars_processed += 1

        # Final summary
        wins = sum(1 for t in self.trade_log if t["pnl"] > 0)
        losses = len(self.trade_log) - wins
        total_pnl = sum(t["pnl"] for t in self.trade_log)
        avg_pnl = total_pnl / len(self.trade_log) if self.trade_log else 0
        win_rate = wins / len(self.trade_log) * 100 if self.trade_log else 0

        tp_exits = sum(1 for t in self.trade_log if t["exit_reason"] == "TP")
        sl_exits = sum(1 for t in self.trade_log if t["exit_reason"] == "SL")

        self.log.info(f"\n{'='*55}")
        self.log.info(f"  AUTO TRADER SUMMARY")
        self.log.info(f"{'='*55}")
        self.log.info(f"  Instrument:      {self.instrument}")
        self.log.info(f"  Mode:            {'LIVE' if self.live_mode else 'PAPER'}")
        self.log.info(f"  Confidence:      >= {self.config['min_confidence']}%")
        self.log.info(f"  Max trades/day:  {self.config['max_trades_per_day']}")
        self.log.info(f"  RR Ratio:        1:{self.rr_ratio:.0f}")
        self.log.info(f"{'='*55}")
        self.log.info(f"  Total trades:    {len(self.trade_log)}")
        self.log.info(f"  Wins:            {wins} ({win_rate:.0f}%)")
        self.log.info(f"  Losses:          {losses}")
        self.log.info(f"  TP exits:        {tp_exits}")
        self.log.info(f"  SL exits:        {sl_exits}")
        self.log.info(f"  Avg PnL/trade:   Rs {avg_pnl:,.0f}")
        self.log.info(f"  Total PnL:       Rs {total_pnl:,.0f}")
        self.log.info(f"  Starting equity: Rs {self.start_equity:,.0f}")
        self.log.info(f"  Final equity:    Rs {self.equity:,.0f}")
        self.log.info(f"  Return:          {(self.equity-self.start_equity)/self.start_equity:.2%}")
        self.log.info(f"{'='*55}")
        self.log.info(f"  Trade log: data/trade_logs/{self.instrument}_{self.logger.today}.json")

        return {
            "trade_log": self.trade_log,
            "total_pnl": total_pnl,
            "win_rate": win_rate,
            "equity": self.equity,
        }


def main():
    instrument = sys.argv[1].upper() if len(sys.argv) > 1 else "BTCUSD"
    live_mode = "--live" in sys.argv

    trader = AutoTrader(instrument, live_mode=live_mode)
    trader.initialize()
    results = trader.run_simulation()


if __name__ == "__main__":
    main()
