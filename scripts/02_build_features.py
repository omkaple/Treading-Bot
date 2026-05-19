"""
Script 02 — Build Features & Labels
====================================
Loads raw candles from the database, computes technical indicators,
and creates direction labels for model training.

Usage:
    python scripts/02_build_features.py

What it does:
    1. Loads candles from data/candles.db
    2. Adds all technical indicators (SMA, EMA, RSI, ATR, BB, etc.)
    3. Creates 10-minute direction labels (UP=1, DOWN=0)
    4. Saves the feature-engineered dataset to data/features.csv
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import load_settings
from data_pipeline.storage import load_candles
from features.feature_builder import build_features, get_feature_columns
from features.labeler import add_labels


def main():
    settings = load_settings()
    pair = settings["instrument"]["name"]

    print("=" * 50)
    print("  STEP 2: Build Features & Labels")
    print("=" * 50)

    # 1. Load raw candles
    df = load_candles(pair=pair)
    if df.empty:
        print("No candles found. Run 01_download_data.py first.")
        return

    print(f"Raw candles: {len(df)} rows")

    # 2. Build features
    df = build_features(df, settings)
    print(f"After feature engineering: {len(df)} rows")

    # 3. Create labels
    df = add_labels(df, settings)
    print(f"After labeling (flat dropped): {len(df)} rows")

    # 4. Show feature columns
    feature_cols = get_feature_columns(settings)
    print(f"\nFeature columns ({len(feature_cols)}):")
    for col in feature_cols:
        print(f"  - {col}")

    # 5. Show label distribution
    print(f"\nLabel distribution:")
    print(df["label"].value_counts().rename({1: "UP", 0: "DOWN"}))

    # 6. Save to CSV
    output_path = "data/features.csv"
    os.makedirs("data", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n[OK] Features saved to {output_path}")
    print(f"   Shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()
