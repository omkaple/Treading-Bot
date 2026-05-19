"""
Label Generator — Triple-Barrier Method
=======================================
Implements Marcos López de Prado's Triple-Barrier Method.

Instead of looking at a fixed point in the future, we define:
    1. Upper Barrier (Take Profit)
    2. Lower Barrier (Stop Loss)
    3. Vertical Barrier (Expiration / Time Limit)

We track the price path to see which barrier is hit first:
    - Hits Upper first -> label = 1 (UP)
    - Hits Lower first -> label = 0 (DOWN)
    - Hits Vertical first (time expires) -> label = -1 (FLAT, dropped)
"""

import pandas as pd
import numpy as np
from config import load_settings


def add_labels(df: pd.DataFrame, settings: dict = None) -> pd.DataFrame:
    """
    Add a 'label' column using the Triple-Barrier Method.
    """
    if settings is None:
        settings = load_settings()

    horizon = settings["labeling"]["horizon_bars"]
    # We use a symmetric barrier for primary model to learn pure direction
    # The actual 1:3 RR is applied by the trading strategy later.
    barrier_mult = settings["labeling"]["flat_threshold_atr_mult"] * 1.5
    atr_col = f"atr_{settings['features']['atr_period']}"

    df = df.copy()
    close_prices = df["close"].values
    high_prices = df["high"].values
    low_prices = df["low"].values
    atr_values = df[atr_col].values

    n = len(df)
    labels = np.full(n, -1)
    future_returns = np.zeros(n)

    print("  Applying Triple-Barrier Method...")

    for i in range(n):
        if np.isnan(atr_values[i]) or atr_values[i] == 0:
            continue
            
        upper_barrier = close_prices[i] + (barrier_mult * atr_values[i])
        lower_barrier = close_prices[i] - (barrier_mult * atr_values[i])
        
        # Vertical barrier limit
        limit = min(i + horizon + 1, n)
        
        # Scan forward to see which barrier is hit first
        hit = False
        for j in range(i + 1, limit):
            if high_prices[j] >= upper_barrier:
                labels[i] = 1
                future_returns[i] = upper_barrier - close_prices[i]
                hit = True
                break
            elif low_prices[j] <= lower_barrier:
                labels[i] = 0
                future_returns[i] = lower_barrier - close_prices[i]
                hit = True
                break
                
        # If no horizontal barrier hit before vertical barrier (expiration)
        if not hit:
            labels[i] = -1
            if limit < n:
                future_returns[i] = close_prices[limit - 1] - close_prices[i]

    df["label"] = labels
    df["future_return"] = future_returns

    # Drop end rows where vertical barrier hasn't expired
    df = df.iloc[:-horizon].copy()

    # Drop FLAT labels (time expired without hitting TP or SL)
    n_flat = (df["label"] == -1).sum()
    n_up = (df["label"] == 1).sum()
    n_down = (df["label"] == 0).sum()

    print(f"  Labels created — UP: {n_up}, DOWN: {n_down}, EXPIRED (dropped): {n_flat}")

    df = df[df["label"] != -1].reset_index(drop=True)
    df["label"] = df["label"].astype(int)

    return df
