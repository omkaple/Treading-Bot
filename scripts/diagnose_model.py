"""Diagnose why accuracy is 50% and find the root cause."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

from config import load_settings
from data_pipeline.downloader import fetch_candles_bulk
from features.feature_builder import build_features, get_feature_columns
from features.labeler import add_labels
from models.trainer import time_series_split

settings = load_settings()
print("=" * 60)
print("  DIAGNOSIS: Why is accuracy only 50%?")
print("=" * 60)

# 1. Fetch data
df = fetch_candles_bulk(symbol="BTCUSD")
print(f"\nCandles downloaded: {len(df)}")

df = build_features(df, settings)
df = add_labels(df, settings)
print(f"Labeled rows: {len(df)}")
up_count = (df["label"] == 1).sum()
down_count = (df["label"] == 0).sum()
print(f"Label balance: UP={up_count} ({up_count/len(df)*100:.1f}%), DOWN={down_count} ({down_count/len(df)*100:.1f}%)")

feature_cols = get_feature_columns(settings)
train_df, val_df, test_df = time_series_split(df, settings)

scaler = StandardScaler()
X_tr = scaler.fit_transform(train_df[feature_cols].values)
X_val = scaler.transform(val_df[feature_cols].values)
X_te = scaler.transform(test_df[feature_cols].values)

# 2. Train and check overfitting
model = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                      verbosity=0, random_state=42, eval_metric="logloss")
model.fit(X_tr, train_df["label"].values)

train_acc = accuracy_score(train_df["label"].values, model.predict(X_tr))
val_acc = accuracy_score(val_df["label"].values, model.predict(X_val))
test_acc = accuracy_score(test_df["label"].values, model.predict(X_te))

print(f"\n--- Overfitting Check ---")
print(f"  Train accuracy: {train_acc:.1%}")
print(f"  Val accuracy:   {val_acc:.1%}")
print(f"  Test accuracy:  {test_acc:.1%}")
print(f"  Overfit gap:    {train_acc - test_acc:.1%}")

# 3. Feature importance
importances = model.feature_importances_
top_idx = np.argsort(importances)[::-1][:15]
print(f"\n--- Top 15 Features ---")
for i in top_idx:
    print(f"  {feature_cols[i]:30s} importance={importances[i]:.4f}")

# 4. Check config
h = settings["labeling"]["horizon_bars"]
ft = settings["labeling"]["flat_threshold_atr_mult"]
tl = settings["strategy"]["threshold_long"]
ts = settings["strategy"]["threshold_short"]
atr_col = "atr_" + str(settings["features"]["atr_period"])
avg_atr = test_df[atr_col].mean()
avg_price = test_df["close"].mean()

print(f"\n--- Config Analysis ---")
print(f"  Horizon: {h} bars ({h*5} min)")
print(f"  Flat threshold: {ft}x ATR")
print(f"  Signal threshold: long={tl}, short={ts}")
print(f"  Avg ATR: ${avg_atr:.2f} ({avg_atr/avg_price*100:.4f}% of price)")
print(f"  Avg Price: ${avg_price:,.0f}")

# 5. Test different horizons
print(f"\n--- Testing Different Horizons ---")
for horizon in [3, 5, 8, 12, 20]:
    temp_settings = settings.copy()
    temp_settings["labeling"] = dict(settings["labeling"])
    temp_settings["labeling"]["horizon_bars"] = horizon
    temp_df = df.copy()
    # Recalculate labels with different horizon
    future_close = temp_df["close"].shift(-horizon)
    future_return = future_close - temp_df["close"]
    threshold = ft * temp_df[atr_col]
    label = pd.Series(-1, index=temp_df.index)
    label[future_return > threshold] = 1
    label[future_return < -threshold] = 0
    label[future_close.isna()] = -1
    valid = label != -1
    n_valid = valid.sum()
    n_up = (label == 1).sum()
    n_down = (label == 0).sum()
    print(f"  Horizon {horizon:2d} bars ({horizon*5:3d}min): {n_valid} samples, UP={n_up}, DOWN={n_down}, balance={n_up/(n_up+n_down)*100:.1f}%")

# 6. Test different flat thresholds
print(f"\n--- Testing Different Flat Thresholds ---")
for ft_test in [0.2, 0.3, 0.5, 0.8, 1.0]:
    future_close = df["close"].shift(-h)
    future_return = future_close - df["close"]
    threshold = ft_test * df[atr_col]
    label = pd.Series(-1, index=df.index)
    label[future_return > threshold] = 1
    label[future_return < -threshold] = 0
    label[future_close.isna()] = -1
    valid = label != -1
    n_valid = valid.sum()
    n_flat = (label == -1).sum() - future_close.isna().sum()
    print(f"  Flat threshold {ft_test}x ATR: {n_valid} samples, {n_flat} flat (dropped)")

print(f"\n--- ROOT CAUSE ---")
if train_acc > 0.65 and test_acc < 0.55:
    print("  OVERFITTING: Model memorizes training data but can't generalize.")
elif train_acc < 0.55:
    print("  UNDERFITTING: Features don't capture enough signal.")
else:
    print("  DISTRIBUTION SHIFT: Market regime changed between train and test periods.")
print(f"\n  Key issues:")
print(f"  1. Horizon={h} bars ({h*5}min) may be too short for BTC")
print(f"  2. Need longer lookback for more training data")
print(f"  3. Need stronger features tuned for crypto volatility")
print(f"  4. Need higher signal confidence threshold to avoid bad trades")
