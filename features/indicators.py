"""
Technical Indicators
====================
Pure functions that take a candle DataFrame and add indicator columns.

Each function:
    - Takes a DataFrame with at least: open, high, low, close
    - Returns the same DataFrame with new column(s) added
    - Never modifies the input in-place (we always .copy() first)

Supported indicators:
    - Log returns (1-bar, 5-bar)
    - Simple Moving Average (SMA)
    - Exponential Moving Average (EMA)
    - Relative Strength Index (RSI)
    - Average True Range (ATR)
    - Bollinger Bands (upper, lower, width)
    - Rolling volatility (standard deviation of returns)
    - Time-of-day and day-of-week features
"""

import numpy as np
import pandas as pd


# ------------------------------------------------------------------
# Returns
# ------------------------------------------------------------------
def add_log_returns(df: pd.DataFrame, periods: list = None) -> pd.DataFrame:
    """
    Add log-return columns for the given look-back periods.

    Log return = ln(close_t / close_{t-n})

    Parameters
    ----------
    df : pd.DataFrame
        Must have a 'close' column.
    periods : list of int
        Look-back periods. Default [1, 5].
    """
    if periods is None:
        periods = [1, 5]

    for p in periods:
        col_name = f"log_return_{p}"
        df[col_name] = np.log(df["close"] / df["close"].shift(p))

    return df


# ------------------------------------------------------------------
# Moving Averages
# ------------------------------------------------------------------
def add_sma(df: pd.DataFrame, period: int, col_name: str = None) -> pd.DataFrame:
    """Add a Simple Moving Average column."""
    col_name = col_name or f"sma_{period}"
    df[col_name] = df["close"].rolling(window=period).mean()
    return df


def add_ema(df: pd.DataFrame, period: int, col_name: str = None) -> pd.DataFrame:
    """Add an Exponential Moving Average column."""
    col_name = col_name or f"ema_{period}"
    df[col_name] = df["close"].ewm(span=period, adjust=False).mean()
    return df


# ------------------------------------------------------------------
# RSI (Relative Strength Index)
# ------------------------------------------------------------------
def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Add RSI (0–100). RSI > 70 = overbought, RSI < 30 = oversold.

    Calculation:
        1. Compute price changes
        2. Separate gains and losses
        3. Smoothed average gain / loss (EWM)
        4. RS = avg_gain / avg_loss
        5. RSI = 100 - 100 / (1 + RS)
    """
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

    rs = avg_gain / avg_loss
    df[f"rsi_{period}"] = 100 - (100 / (1 + rs))
    return df


# ------------------------------------------------------------------
# ATR (Average True Range)
# ------------------------------------------------------------------
def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Add ATR — measures volatility.

    True Range = max of:
        high - low
        |high - previous close|
        |low  - previous close|
    ATR = rolling mean of True Range
    """
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df[f"atr_{period}"] = true_range.rolling(window=period).mean()
    return df


# ------------------------------------------------------------------
# Bollinger Bands
# ------------------------------------------------------------------
def add_bollinger_bands(
    df: pd.DataFrame, period: int = 20, num_std: float = 2.0
) -> pd.DataFrame:
    """
    Add Bollinger Band columns: bb_upper, bb_lower, bb_width.

    - Middle band = SMA(period)
    - Upper band  = middle + num_std × rolling_std
    - Lower band  = middle - num_std × rolling_std
    - Width = (upper - lower) / middle   (normalised)
    """
    middle = df["close"].rolling(window=period).mean()
    rolling_std = df["close"].rolling(window=period).std()

    df["bb_upper"] = middle + num_std * rolling_std
    df["bb_lower"] = middle - num_std * rolling_std
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / middle
    return df


# ------------------------------------------------------------------
# Rolling Volatility
# ------------------------------------------------------------------
def add_volatility(df: pd.DataFrame, period: int = 10) -> pd.DataFrame:
    """
    Add rolling standard deviation of 1-bar log returns.

    This is a simple measure of recent price volatility.
    """
    if "log_return_1" not in df.columns:
        df = add_log_returns(df, periods=[1])

    df[f"volatility_{period}"] = df["log_return_1"].rolling(window=period).std()
    return df


# ------------------------------------------------------------------
# Time Features
# ------------------------------------------------------------------
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add cyclical time-of-day and day-of-week features.

    We use sin/cos encoding so that 23:00 and 00:00 are close together
    (unlike raw hour numbers where 23 and 0 are far apart).
    """
    ts = df["timestamp"]
    hour = ts.dt.hour + ts.dt.minute / 60.0
    day = ts.dt.dayofweek

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["day_sin"] = np.sin(2 * np.pi * day / 5)   # 5 trading days
    df["day_cos"] = np.cos(2 * np.pi * day / 5)
    return df
