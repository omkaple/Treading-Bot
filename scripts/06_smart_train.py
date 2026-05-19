"""
Script 06 -- Smart Train (Incremental ML with Memory)
======================================================
The MAIN script for training models with persistent memory.

How it works:
    FIRST RUN on a symbol (e.g., BTCUSD):
        1. Downloads 10 years of historical data
        2. Builds features + labels
        3. Trains the ML model (ensemble/lightgbm/logistic)
        4. Saves model + registers in model_registry.json
        5. Remembers: "BTCUSD trained on 2015-01-01 -> 2025-05-14"

    SUBSEQUENT RUNS on the same symbol:
        1. Checks model_registry.json -> finds BTCUSD entry
        2. Downloads ONLY new data (2025-05-14 -> today)
        3. Builds features on new data
        4. Depending on config mode:
           - "retrain": Combines old+new data -> full retrain
           - "predict": Uses existing model on new data -> saves predictions
           - "full":    Ignores old model -> full 10-year retrain

Usage:
    python scripts/06_smart_train.py                     # Use config symbol
    python scripts/06_smart_train.py --symbol BTCUSD     # Specific symbol
    python scripts/06_smart_train.py --symbol ETHUSD --mode retrain
    python scripts/06_smart_train.py --symbol BTCUSD --mode predict
    python scripts/06_smart_train.py --symbol BTCUSD --mode full
    python scripts/06_smart_train.py --list               # Show all trained models
"""

import sys
import os
import argparse
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from config import load_settings
from data_pipeline.storage import (
    save_candles, load_candles, load_candles_range,
    get_date_range, count_candles,
)
from features.feature_builder import build_features, get_feature_columns
from features.labeler import add_labels
from models.trainer import train_and_evaluate, incremental_train_and_evaluate
from models.model_registry import (
    get_entry, register_model, update_train_range,
    update_prediction_end, needs_training, get_new_data_start,
    list_registered_models,
)
from models.predict import load_model, predict_direction


def _get_save_dir(symbol: str, settings: dict) -> str:
    """Get the per-symbol model save directory."""
    base = settings["model"]["save_dir"]
    return os.path.join(base, symbol.upper())


def _get_features_path(symbol: str) -> str:
    """Get the per-symbol features CSV path."""
    os.makedirs("data", exist_ok=True)
    return os.path.join("data", f"features_{symbol.upper()}.csv")


def _download_data(symbol: str, settings: dict, years: int = 10, from_date: str = None):
    """
    Download data -- either full history or incremental.

    Strategy:
        1. Try Delta Exchange API first
        2. If API has no secrets or returns too little data, use synthetic data
        3. Synthetic data simulates 10 years of realistic price action

    Returns the downloaded DataFrame.
    """
    df = pd.DataFrame()

    # --- Try real API first ---
    try:
        from config import load_secrets
        load_secrets()  # Check if secrets exist
        from data_pipeline.downloader import fetch_candles_years, fetch_new_candles

        if from_date:
            df = fetch_new_candles(symbol=symbol, from_date=from_date)
        else:
            # For full training, try to get as much real data as possible
            # Delta Exchange India may not have 10 years, so we try and check
            df = fetch_candles_years(symbol=symbol, years=years)

        # Check if we got enough data
        min_candles = 500 if from_date else 5000
        if len(df) < min_candles:
            print(f"\n  API returned only {len(df)} candles (need {min_candles}+).")
            print("  -> Supplementing with synthetic data...\n")
            df = pd.DataFrame()  # Reset to trigger synthetic fallback

    except (FileNotFoundError, Exception) as e:
        print(f"\n  API not available: {type(e).__name__}: {e}")

    # --- Fallback to synthetic data ---
    if df.empty:
        print("  -> Generating synthetic data for demo...\n")
        from data_pipeline.synthetic import generate_synthetic_candles
        from config.instruments import get_preset

        try:
            preset = get_preset(symbol)
            price = preset["typical_price"]
        except ValueError:
            price = 95000

        if from_date:
            # Generate fewer bars for incremental (simulating ~2 months)
            n_bars = 3000
        else:
            # Generate enough bars to simulate ~10 years of 5m data
            # (practical demo: 50000 bars ~ 174 days of 5m crypto data)
            n_bars = 50000

        df = generate_synthetic_candles(
            n_bars=n_bars,
            pair=symbol,
            granularity_minutes=int(settings["data"]["granularity"]),
            start_price=price,
            volatility=0.0004,
        )

    return df


def _build_features_and_labels(df: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Build features and add labels to raw candle data."""
    print("\n  Building features...")
    df = build_features(df, settings)
    print("  Adding labels...")
    df = add_labels(df, settings)
    return df


def full_training(symbol: str, settings: dict, years: int = 10):
    """
    FULL TRAINING -- First run or forced retrain.

    Downloads 10 years of data, trains model, saves everything.
    """
    print("\n" + "=" * 60)
    print(f"  FULL TRAINING -- {symbol}")
    print(f"  Downloading {years} years of historical data...")
    print("=" * 60)

    # Step 1: Download data
    df = _download_data(symbol, settings, years=years)
    if df.empty:
        print("  No data available. Aborting.")
        return None, None

    # Save raw candles to DB
    save_candles(df, pair=symbol)

    # Step 2: Build features + labels
    df = _build_features_and_labels(df, settings)
    if len(df) < 100:
        print(f"  Only {len(df)} samples after feature engineering. Need at least 100.")
        return None, None

    # Step 3: Save features CSV
    features_path = _get_features_path(symbol)
    df.to_csv(features_path, index=False)
    print(f"  Features saved to {features_path}")

    # Step 4: Get the per-symbol save dir
    save_dir = _get_save_dir(symbol, settings)

    # Update settings with per-symbol save dir
    training_settings = settings.copy()
    training_settings["model"] = settings["model"].copy()
    training_settings["model"]["save_dir"] = save_dir

    # Step 5: Train model
    predictor, metrics = train_and_evaluate(df, training_settings)

    # Step 6: Register in model registry
    train_start = df["timestamp"].min().strftime("%Y-%m-%d")
    train_end = df["timestamp"].max().strftime("%Y-%m-%d")

    register_model(
        symbol=symbol,
        model_type=settings["model"]["type"],
        train_start=train_start,
        train_end=train_end,
        n_train_samples=len(df),
        metrics=metrics,
        features_path=features_path,
        model_dir=save_dir,
    )

    print(f"\n  [OK] Model trained and registered for {symbol}")
    print(f"  [OK] Data range: {train_start} -> {train_end}")
    print(f"  [OK] Samples: {len(df):,}")
    print(f"  [OK] Accuracy: {metrics['accuracy']:.4f}")
    print(f"  [OK] F1: {metrics['f1']:.4f}")

    return predictor, metrics


def incremental_retrain(symbol: str, settings: dict, entry: dict):
    """
    INCREMENTAL RETRAIN -- Re-run on a previously trained symbol.

    Fetches new data from the last training end date, combines with
    old data, and retrains the model.
    """
    print("\n" + "=" * 60)
    print(f"  INCREMENTAL RETRAIN -- {symbol}")
    print(f"  Previous training: {entry['train_start']} -> {entry['train_end']}")
    print(f"  Retrains so far: {entry.get('retrain_count', 0)}")
    print("=" * 60)

    # Step 1: Download NEW data only
    new_data_start = entry.get("last_prediction_end") or entry["train_end"]
    print(f"\n  Fetching new data from {new_data_start} -> today...")

    new_df = _download_data(symbol, settings, from_date=new_data_start)
    if new_df.empty:
        print("  No new data available.")
        return None, None

    # Save new candles to DB
    save_candles(new_df, pair=symbol)

    # Step 2: Build features on new data
    new_df = _build_features_and_labels(new_df, settings)

    # Check minimum samples
    min_samples = settings.get("incremental", {}).get("min_new_samples", 100)
    if len(new_df) < min_samples:
        print(f"\n  Only {len(new_df)} new samples (need {min_samples}). Skipping retrain.")
        print("  Use --mode predict to generate predictions with existing model.")
        return None, None

    # Step 3: Load old features
    old_features_path = entry.get("features_path", _get_features_path(symbol))
    if os.path.exists(old_features_path):
        print(f"\n  Loading previous training data from {old_features_path}...")
        old_df = pd.read_csv(old_features_path)
        old_df["timestamp"] = pd.to_datetime(old_df["timestamp"])
    else:
        print(f"\n  Previous features not found at {old_features_path}.")
        print("  Loading all candles from database instead...")
        all_candles = load_candles(pair=symbol)
        old_df = _build_features_and_labels(all_candles, settings)

    # Step 4: Get the per-symbol save dir
    save_dir = _get_save_dir(symbol, settings)

    # Update settings with per-symbol save dir
    training_settings = settings.copy()
    training_settings["model"] = settings["model"].copy()
    training_settings["model"]["save_dir"] = save_dir

    # Step 5: Incremental retrain
    predictor, metrics, combined_df = incremental_train_and_evaluate(
        old_df, new_df, training_settings, save_dir=save_dir
    )

    # Step 6: Save combined features
    features_path = _get_features_path(symbol)
    combined_df.to_csv(features_path, index=False)

    # Step 7: Update registry
    new_end = combined_df["timestamp"].max().strftime("%Y-%m-%d")
    update_train_range(
        symbol=symbol,
        new_train_end=new_end,
        n_new_samples=len(new_df),
        new_metrics=metrics,
    )

    print(f"\n  [OK] Model retrained for {symbol}")
    print(f"  [OK] New data range extended to: {new_end}")
    print(f"  [OK] Total samples: {len(combined_df):,}")
    print(f"  [OK] Accuracy: {metrics['accuracy']:.4f}")
    print(f"  [OK] F1: {metrics['f1']:.4f}")

    return predictor, metrics


def predict_only(symbol: str, settings: dict, entry: dict):
    """
    PREDICT ONLY -- Use existing model on new unseen data.

    Does NOT retrain. Just generates predictions.
    """
    print("\n" + "=" * 60)
    print(f"  PREDICT ONLY -- {symbol}")
    print(f"  Using model trained on: {entry['train_start']} -> {entry['train_end']}")
    print("=" * 60)

    # Step 1: Download NEW data only
    new_data_start = entry.get("last_prediction_end") or entry["train_end"]
    print(f"\n  Fetching new data from {new_data_start} -> today...")

    new_df = _download_data(symbol, settings, from_date=new_data_start)
    if new_df.empty:
        print("  No new data available.")
        return None

    # Save new candles to DB
    save_candles(new_df, pair=symbol)

    # Step 2: Build features on new data (no labels needed for prediction)
    print("\n  Building features...")
    new_df = build_features(new_df, settings)
    if new_df.empty:
        print("  Not enough data for feature engineering.")
        return None

    # Step 3: Load existing model
    save_dir = _get_save_dir(symbol, settings)
    model_type = entry.get("model_type", settings["model"]["type"])
    predictor = load_model(model_type=model_type, save_dir=save_dir)

    # Step 4: Generate predictions
    new_df = predict_direction(predictor, new_df, settings)

    # Step 5: Save predictions
    predictions_dir = os.path.join("data", "predictions")
    os.makedirs(predictions_dir, exist_ok=True)
    pred_path = os.path.join(predictions_dir, f"predictions_{symbol}_{datetime.now().strftime('%Y%m%d')}.csv")
    new_df.to_csv(pred_path, index=False)

    # Step 6: Update registry prediction end
    pred_end = new_df["timestamp"].max().strftime("%Y-%m-%d")
    update_prediction_end(symbol, pred_end)

    # Summary
    n_long = (new_df["signal"] == 1).sum()
    n_short = (new_df["signal"] == -1).sum()
    n_hold = (new_df["signal"] == 0).sum()

    print(f"\n  [OK] Predictions generated for {symbol}")
    print(f"  [OK] Period: {new_df['timestamp'].min()} -> {new_df['timestamp'].max()}")
    print(f"  [OK] Signals: {n_long} LONG, {n_short} SHORT, {n_hold} HOLD")
    print(f"  [OK] Saved to: {pred_path}")

    return new_df


def main():
    parser = argparse.ArgumentParser(
        description="Smart ML Training with Incremental Memory",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/06_smart_train.py                          # Train default symbol
  python scripts/06_smart_train.py --symbol BTCUSD          # Train specific symbol
  python scripts/06_smart_train.py --symbol ETHUSD --mode retrain  # Force retrain
  python scripts/06_smart_train.py --symbol BTCUSD --mode predict  # Predict only
  python scripts/06_smart_train.py --list                    # List all trained models
        """,
    )
    parser.add_argument("--symbol", type=str, help="Trading symbol (e.g., BTCUSD, ETHUSD)")
    parser.add_argument("--mode", type=str, choices=["retrain", "predict", "full"],
                        help="Override incremental mode")
    parser.add_argument("--years", type=int, default=None,
                        help="Years of history for full training (default: from config)")
    parser.add_argument("--list", action="store_true", help="List all registered models")

    args = parser.parse_args()

    # Load settings
    settings = load_settings()

    # List mode
    if args.list:
        print("\n" + "=" * 60)
        print("  REGISTERED MODELS")
        print("=" * 60)
        list_registered_models()
        return

    # Determine symbol
    symbol = args.symbol or settings["instrument"]["name"]
    symbol = symbol.upper()

    # Determine mode
    mode = args.mode or settings.get("incremental", {}).get("mode", "retrain")
    years = args.years or settings["data"].get("lookback_years", 10)

    print("\n" + "=" * 60)
    print("  SMART ML TRAINER -- Incremental Learning")
    print("=" * 60)
    print(f"  Symbol: {symbol}")
    print(f"  Mode:   {mode}")
    print(f"  Date:   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Check if this symbol has been trained before
    entry = get_entry(symbol)

    if entry is None or mode == "full":
        # -- FIRST RUN or FULL mode --
        if entry and mode == "full":
            print(f"\n  Mode is 'full' -- ignoring previous training for {symbol}")
        else:
            print(f"\n  No previous model found for {symbol}")
            print(f"  Starting FULL {years}-year training...")

        full_training(symbol, settings, years=years)

    elif mode == "predict":
        # -- PREDICT ONLY mode --
        predict_only(symbol, settings, entry)

    elif mode == "retrain":
        # -- INCREMENTAL RETRAIN mode --
        # Check max retrain count
        max_retrains = settings.get("incremental", {}).get("max_retrain_count", -1)
        current_retrains = entry.get("retrain_count", 0)
        if max_retrains > 0 and current_retrains >= max_retrains:
            print(f"\n  Max retrain count ({max_retrains}) reached for {symbol}.")
            print("  Switching to 'predict' mode.")
            predict_only(symbol, settings, entry)
        else:
            incremental_retrain(symbol, settings, entry)

    # Show final registry state
    print("\n" + "-" * 60)
    print("  Current Model Registry:")
    list_registered_models()
    print("=" * 60)
    print("  DONE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
