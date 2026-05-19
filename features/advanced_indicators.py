"""
Advanced Technical Indicators
=============================
Additional indicators beyond the basics for higher accuracy:
    - MACD (Moving Average Convergence Divergence)
    - Stochastic Oscillator (%K, %D)
    - Williams %R
    - CCI (Commodity Channel Index)
    - ADX (Average Directional Index) -- trend strength
    - Ichimoku Cloud components
    - Price relative to multiple MAs
    - Rate of Change (ROC)
    - Money Flow Index (MFI)
"""

import numpy as np
import pandas as pd


def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """
    MACD = EMA(fast) - EMA(slow)
    Signal = EMA(MACD, signal)
    Histogram = MACD - Signal

    Bullish when MACD crosses above signal, bearish when below.
    """
    ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = df["close"].ewm(span=slow, adjust=False).mean()

    df["macd_line"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd_line"].ewm(span=signal, adjust=False).mean()
    df["macd_histogram"] = df["macd_line"] - df["macd_signal"]

    # Normalize MACD to price scale (makes it comparable across instruments)
    df["macd_normalized"] = df["macd_line"] / df["close"]
    return df


def add_stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> pd.DataFrame:
    """
    Stochastic Oscillator.
    %K = (Close - Lowest Low) / (Highest High - Lowest Low) * 100
    %D = SMA(%K, d_period)

    Overbought > 80, Oversold < 20.
    """
    low_min = df["low"].rolling(k_period).min()
    high_max = df["high"].rolling(k_period).max()
    range_safe = (high_max - low_min).replace(0, 1e-10)

    df["stoch_k"] = 100 * (df["close"] - low_min) / range_safe
    df["stoch_d"] = df["stoch_k"].rolling(d_period).mean()
    return df


def add_williams_r(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Williams %R: similar to stochastic but inverted.
    %R = (Highest High - Close) / (Highest High - Lowest Low) * -100

    Overbought: -20 to 0, Oversold: -80 to -100.
    """
    high_max = df["high"].rolling(period).max()
    low_min = df["low"].rolling(period).min()
    range_safe = (high_max - low_min).replace(0, 1e-10)

    df["williams_r"] = -100 * (high_max - df["close"]) / range_safe
    return df


def add_cci(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    """
    Commodity Channel Index.
    CCI = (Typical Price - SMA(TP)) / (0.015 * Mean Deviation)

    > +100 = overbought, < -100 = oversold.
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3
    sma_tp = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    mad_safe = mad.replace(0, 1e-10)

    df["cci"] = (tp - sma_tp) / (0.015 * mad_safe)
    return df


def add_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Average Directional Index -- measures trend STRENGTH (not direction).
    ADX > 25 = strong trend, ADX < 20 = weak/no trend.

    Also outputs +DI and -DI for direction.
    """
    h = df["high"]
    l = df["low"]
    c = df["close"]

    plus_dm = h.diff()
    minus_dm = -l.diff()

    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

    # True Range
    tr1 = h - l
    tr2 = (h - c.shift(1)).abs()
    tr3 = (l - c.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(span=period, adjust=False).mean()
    atr_safe = atr.replace(0, 1e-10)

    plus_di = 100 * plus_dm.ewm(span=period, adjust=False).mean() / atr_safe
    minus_di = 100 * minus_dm.ewm(span=period, adjust=False).mean() / atr_safe

    di_sum = (plus_di + minus_di).replace(0, 1e-10)
    dx = 100 * (plus_di - minus_di).abs() / di_sum
    adx = dx.ewm(span=period, adjust=False).mean()

    df["adx"] = adx
    df["plus_di"] = plus_di
    df["minus_di"] = minus_di
    df["di_diff"] = plus_di - minus_di  # Positive = bullish trend
    return df


def add_roc(df: pd.DataFrame, periods: list = None) -> pd.DataFrame:
    """Rate of Change = (close - close_n) / close_n * 100"""
    if periods is None:
        periods = [5, 10, 20]
    for p in periods:
        shifted = df["close"].shift(p)
        shifted_safe = shifted.replace(0, 1e-10)
        df[f"roc_{p}"] = (df["close"] - shifted) / shifted_safe * 100
    return df


def add_mfi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Money Flow Index -- volume-weighted RSI.
    Uses typical price * volume to measure buying/selling pressure.
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3
    mf = tp * df["volume"]

    pos_mf = mf.where(tp > tp.shift(1), 0)
    neg_mf = mf.where(tp < tp.shift(1), 0)

    pos_sum = pos_mf.rolling(period).sum()
    neg_sum = neg_mf.rolling(period).sum()
    neg_sum_safe = neg_sum.replace(0, 1e-10)

    mf_ratio = pos_sum / neg_sum_safe
    df["mfi"] = 100 - (100 / (1 + mf_ratio))
    return df


def add_price_ma_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Price position relative to multiple moving averages.
    These are scale-invariant (work for any instrument).
    """
    for period in [10, 20, 50]:
        sma = df["close"].rolling(period).mean()
        sma_safe = sma.replace(0, 1e-10)
        # Distance from MA as % of price
        df[f"price_vs_sma_{period}"] = (df["close"] - sma) / sma_safe * 100

    # MA crossover signals
    sma_10 = df["close"].rolling(10).mean()
    sma_20 = df["close"].rolling(20).mean()
    sma_50 = df["close"].rolling(50).mean()

    df["ma_cross_10_20"] = (sma_10 > sma_20).astype(int)
    df["ma_cross_10_50"] = (sma_10 > sma_50).astype(int)
    df["ma_cross_20_50"] = (sma_20 > sma_50).astype(int)

    return df


def add_all_advanced_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Chain all advanced indicators in one call."""
    df = add_macd(df)
    df = add_stochastic(df)
    df = add_williams_r(df)
    df = add_cci(df)
    df = add_adx(df)
    df = add_roc(df)
    df = add_mfi(df)
    df = add_price_ma_features(df)
    return df
