"""
Script 03 — Train Model
========================
Trains a classification model to predict 10-minute price direction.

Usage:
    python scripts/03_train_model.py

What it does:
    1. Loads the feature-engineered dataset from data/features.csv
    2. Splits into train / validation / test (time-series order)
    3. Trains the configured model (logistic or lightgbm)
    4. Evaluates on test set (accuracy, precision, recall, F1, PnL)
    5. Saves the best model to models/saved/
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from config import load_settings
from models.trainer import train_and_evaluate


def main():
    settings = load_settings()
    model_type = settings["model"]["type"]

    print("=" * 50)
    print("  STEP 3: Train Model")
    print("=" * 50)
    print(f"  Model type: {model_type}")
    print()

    # 1. Load features
    features_path = "data/features.csv"
    if not os.path.exists(features_path):
        print(f"Feature file not found at {features_path}.")
        print("Run 02_build_features.py first.")
        return

    df = pd.read_csv(features_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    print(f"Loaded {len(df)} samples with {df.shape[1]} columns")
    print(f"Label distribution:\n{df['label'].value_counts()}\n")

    # 2. Train and evaluate
    predictor, metrics = train_and_evaluate(df, settings)

    # 3. Summary
    print("\n[OK] Training complete!")
    print(f"   Model saved to: {settings['model']['save_dir']}/")
    print(f"   Accuracy:       {metrics['accuracy']:.4f}")
    print(f"   F1 Score:       {metrics['f1']:.4f}")
    print(f"   Hit Rate:       {metrics['directional_hit_rate']:.4f}")
    print(f"   Simulated PnL:  {metrics['simulated_pnl']:.6f}")


if __name__ == "__main__":
    main()
