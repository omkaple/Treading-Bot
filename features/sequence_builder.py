"""
Sequence Feature Builder -- Time-Series Window Creator
=======================================================
Converts flat feature DataFrames into sliding-window sequences
for LSTM/GRU/Transformer models.

The key insight: standard ML models (LightGBM, XGBoost) see each
row independently. Time-series models (LSTM, GRU) see SEQUENCES of
rows, capturing temporal patterns like:
    - Momentum building over 30+ bars
    - Regime changes (trending -> ranging)
    - Multi-bar candlestick patterns
    - Volume accumulation patterns

This module also adds lag-based features that help even standard
tree models capture temporal dependencies.
"""

import numpy as np
import pandas as pd
from typing import Tuple


def add_lag_features(df: pd.DataFrame, feature_cols: list, lags: list = None) -> pd.DataFrame:
    """
    Add lagged versions of key features.

    For each feature and each lag, creates a new column:
        feature_lag_N = feature value N bars ago

    This helps tree-based models see temporal patterns.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered DataFrame.
    feature_cols : list
        Columns to create lags for (use a subset of important ones).
    lags : list of int
        Lag periods. Default [1, 3, 5, 10].

    Returns
    -------
    pd.DataFrame with new lag columns added.
    """
    if lags is None:
        lags = [1, 3, 5, 10]

    df = df.copy()

    # Only lag a subset of the most important features to avoid explosion
    important_features = [
        c for c in feature_cols if any(k in c for k in [
            "log_return", "rsi", "macd", "stoch_k", "adx",
            "bb_width", "volatility", "cci", "mfi", "roc",
        ])
    ]

    for col in important_features:
        for lag in lags:
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)

    return df


def add_rolling_stats(df: pd.DataFrame, feature_cols: list,
                      windows: list = None) -> pd.DataFrame:
    """
    Add rolling statistics (mean, std, min, max) for key features.

    These capture the DISTRIBUTION of recent feature values,
    giving the model context about feature trends.
    """
    if windows is None:
        windows = [5, 15, 30]

    df = df.copy()

    # Only compute rolling stats for the most important features
    key_features = [
        c for c in feature_cols if any(k in c for k in [
            "log_return_1", "rsi", "volume", "atr", "bb_width",
        ])
    ]

    for col in key_features:
        for w in windows:
            df[f"{col}_rmean_{w}"] = df[col].rolling(w).mean()
            df[f"{col}_rstd_{w}"] = df[col].rolling(w).std()

    return df


def add_return_based_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add features derived from price returns that capture temporal patterns.

    These features are specifically designed for financial time-series:
        - Cumulative returns (momentum)
        - Return volatility ratios (Sharpe-like)
        - Trend consistency (fraction of positive bars)
        - Mean-reversion signals
    """
    df = df.copy()
    close = df["close"]

    # --- Cumulative returns over different horizons ---
    for period in [5, 10, 20, 40]:
        df[f"cum_return_{period}"] = close.pct_change(period)

    # --- Sharpe-like ratio: return / volatility ---
    for period in [10, 20]:
        ret = close.pct_change()
        roll_mean = ret.rolling(period).mean()
        roll_std = ret.rolling(period).std().replace(0, 1e-10)
        df[f"sharpe_{period}"] = roll_mean / roll_std

    # --- Trend consistency: fraction of up bars ---
    for period in [10, 20]:
        up_bars = (close.diff() > 0).astype(float)
        df[f"trend_consistency_{period}"] = up_bars.rolling(period).mean()

    # --- Mean-reversion: distance from rolling mean in stdev units ---
    for period in [20, 50]:
        rm = close.rolling(period).mean()
        rstd = close.rolling(period).std().replace(0, 1e-10)
        df[f"zscore_{period}"] = (close - rm) / rstd

    # --- Realized volatility ratio (short/long) ---
    ret = close.pct_change()
    vol_5 = ret.rolling(5).std().replace(0, 1e-10)
    vol_20 = ret.rolling(20).std().replace(0, 1e-10)
    df["vol_ratio_5_20"] = vol_5 / vol_20

    # --- Maximum drawdown (rolling 20 bars) ---
    roll_max = close.rolling(20).max()
    df["rolling_drawdown_20"] = (close - roll_max) / roll_max.replace(0, 1e-10)

    # --- Price velocity (1st derivative) and acceleration (2nd derivative) ---
    df["price_velocity_5"] = close.diff(5) / close.shift(5).replace(0, 1e-10)
    df["price_acceleration_5"] = df["price_velocity_5"].diff(5)

    return df


def create_sequences(
    X: np.ndarray,
    y: np.ndarray = None,
    seq_length: int = 60,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert flat feature arrays into sliding-window sequences.

    For LSTM/GRU: input shape changes from (N, features) to
    (N-seq_length, seq_length, features).

    Parameters
    ----------
    X : np.ndarray, shape (N, n_features)
        Feature matrix.
    y : np.ndarray, shape (N,), optional
        Labels. If provided, returns aligned labels.
    seq_length : int
        Number of past bars to include in each sequence.

    Returns
    -------
    X_seq : np.ndarray, shape (N-seq_length, seq_length, n_features)
    y_seq : np.ndarray, shape (N-seq_length,) or None
    """
    n_samples = len(X)
    if n_samples < seq_length:
        raise ValueError(f"Need at least {seq_length} samples, got {n_samples}")

    sequences = []
    labels = []

    for i in range(seq_length, n_samples):
        sequences.append(X[i - seq_length:i])
        if y is not None:
            labels.append(y[i])

    X_seq = np.array(sequences, dtype=np.float32)
    y_seq = np.array(labels, dtype=np.int64) if y is not None else None

    return X_seq, y_seq


def get_timeseries_feature_columns(settings: dict = None) -> list:
    """
    Return the additional time-series feature columns.

    These are added on top of the standard feature columns.
    """
    columns = []

    # Cumulative returns
    for p in [5, 10, 20, 40]:
        columns.append(f"cum_return_{p}")

    # Sharpe-like ratios
    for p in [10, 20]:
        columns.append(f"sharpe_{p}")

    # Trend consistency
    for p in [10, 20]:
        columns.append(f"trend_consistency_{p}")

    # Z-scores
    for p in [20, 50]:
        columns.append(f"zscore_{p}")

    # Vol ratio, drawdown, velocity, acceleration
    columns += [
        "vol_ratio_5_20",
        "rolling_drawdown_20",
        "price_velocity_5",
        "price_acceleration_5",
    ]

    return columns
