"""
Script 05 — Run Live Trading (Demo Mode)
==========================================
Starts the live trading loop in DEMO/paper mode by default.

Usage:
    python scripts/05_run_live.py

What it does:
    1. Connects to the Delta Exchange India API
    2. Fetches candles every poll_interval seconds
    3. Computes features -> predicts direction -> decides trades
    4. Logs all signals and trades
    5. Does NOT place real orders unless live_mode=true in config

To stop: press Ctrl+C
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_settings
from live_trading.runner import run_live


def main():
    settings = load_settings()

    print("=" * 50)
    print("  STEP 5: Live Trading")
    print("=" * 50)
    print(f"  Pair:     {settings['instrument']['name']}")
    print(f"  Interval: {settings['live']['poll_interval_seconds']}s")
    print(f"  Mode:     {'[LIVE] LIVE' if settings['live']['live_mode'] else '[DEMO] DEMO'}")
    print()

    # Check that model exists
    save_dir = settings["model"]["save_dir"]
    if not os.path.exists(save_dir) or not os.listdir(save_dir):
        print(f"No trained model found in {save_dir}/")
        print("Run 03_train_model.py first.")
        return

    run_live(settings)


if __name__ == "__main__":
    main()
