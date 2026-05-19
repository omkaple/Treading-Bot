"""
Script 04 — Run Backtest
=========================
Backtests the trained model on historical data with full risk management.

Usage:
    python scripts/04_run_backtest.py

What it does:
    1. Loads features from data/features.csv
    2. Splits off the test set (newest 20%)
    3. Loads the trained model
    4. Runs the backtesting engine with strategy rules + risk management
    5. Prints summary metrics and saves the equity curve
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from config import load_settings
from models.predict import load_model
from models.trainer import time_series_split
from backtest.engine import run_backtest
from monitoring.analysis import plot_equity_curve, plot_return_distribution
from monitoring.logger import TradeLogger


def main():
    settings = load_settings()

    print("=" * 50)
    print("  STEP 4: Run Backtest")
    print("=" * 50)

    # 1. Load features
    features_path = "data/features.csv"
    if not os.path.exists(features_path):
        print("Feature file not found. Run scripts 01 and 02 first.")
        return

    df = pd.read_csv(features_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    print(f"Loaded {len(df)} samples")

    # 2. Get the test split (we only backtest on unseen data)
    _, _, test_df = time_series_split(df, settings)
    print(f"Test set: {len(test_df)} bars")
    print(f"  From: {test_df['timestamp'].iloc[0]}")
    print(f"  To:   {test_df['timestamp'].iloc[-1]}")

    # 3. Load trained model
    predictor = load_model()

    # 4. Run backtest
    results = run_backtest(test_df, predictor, settings)

    # 5. Log trades
    logger = TradeLogger(settings=settings, source="backtest")
    for trade in results["trade_log"]:
        direction = 1 if trade["direction"] == "LONG" else -1
        logger.log_trade(
            pair=settings["instrument"]["name"],
            direction=direction,
            entry_price=trade["entry_price"],
            exit_price=trade["exit_price"],
            pnl=trade["pnl"],
        )

    # 6. Save equity curve to CSV
    eq_path = "data/equity_curve.csv"
    eq_df = pd.DataFrame({"equity": results["equity_curve"]})
    eq_df.to_csv(eq_path, index=False)
    print(f"\nEquity curve saved to {eq_path}")

    # 7. Save trade log to CSV
    tl_path = "data/backtest_trades.csv"
    tl_df = pd.DataFrame(results["trade_log"])
    if not tl_df.empty:
        tl_df.to_csv(tl_path, index=False)
        print(f"Trade log saved to {tl_path}")

    # 8. Plots
    print("\nGenerating plots...")
    plot_equity_curve(results["equity_curve"], save_path="data/equity_curve.png")

    if not tl_df.empty:
        plot_return_distribution(tl_df, save_path="data/pnl_distribution.png")

    print("\n[OK] Backtest complete!")


if __name__ == "__main__":
    main()
