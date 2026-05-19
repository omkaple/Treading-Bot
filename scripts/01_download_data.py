"""
Script 01 -- Download Data (or Generate Synthetic)
===================================================
Downloads candles from Delta Exchange India API if credentials are set up.
Otherwise, generates synthetic crypto data for demo purposes.

Usage:
    python scripts/01_download_data.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_settings
from data_pipeline.storage import save_candles, load_candles


def main():
    settings = load_settings()
    symbol = settings["instrument"]["name"]

    print("=" * 50)
    print("  STEP 1: Download / Generate Data")
    print("=" * 50)
    print(f"  Instrument: {symbol}")
    print()

    # Try Delta Exchange API first, fall back to synthetic
    try:
        from config import load_secrets
        secrets = load_secrets()
        from data_pipeline.downloader import fetch_candles_bulk
        df = fetch_candles_bulk(symbol=symbol)
    except (FileNotFoundError, Exception) as e:
        print(f"  Delta Exchange API not available: {type(e).__name__}: {e}")
        print("  -> Generating synthetic data for demo...")
        print()
        from data_pipeline.synthetic import generate_synthetic_candles
        from config.instruments import get_preset
        try:
            preset = get_preset(symbol)
            price = preset["typical_price"]
        except ValueError:
            price = 95000  # Default to BTC price
        df = generate_synthetic_candles(
            n_bars=15000,
            pair=symbol,
            granularity_minutes=5,
            start_price=price,
            volatility=0.0004,  # Crypto is more volatile
        )

    if df.empty:
        print("No data generated. Exiting.")
        return

    # Save to SQLite
    save_candles(df, pair=symbol)

    # Verify
    loaded = load_candles(pair=symbol)
    print(f"\nVerification -- loaded {len(loaded)} candles from database.")
    print(loaded.head())
    print(f"\nDate range: {loaded['timestamp'].min()} -> {loaded['timestamp'].max()}")
    print("\n[OK] Data download complete!")


if __name__ == "__main__":
    main()
