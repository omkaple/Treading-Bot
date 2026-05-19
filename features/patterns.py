"""
Candlestick & Chart Pattern Recognition
========================================
Detects common candlestick patterns and price action patterns
from historical OHLCV data.

Patterns detected:
    SINGLE-BAR:  Doji, Hammer, Inverted Hammer, Shooting Star,
                 Marubozu (bullish/bearish)
    DOUBLE-BAR:  Engulfing (bullish/bearish), Harami, Tweezer
    TRIPLE-BAR:  Morning Star, Evening Star, Three White Soldiers,
                 Three Black Crows
    PRICE ACTION: Higher Highs/Lows, Lower Highs/Lows, Trend Strength,
                  Support/Resistance proximity
"""

import numpy as np
import pandas as pd


# ==================================================================
# Helper: body and shadow sizes
# ==================================================================
def _body(o, c):
    return abs(c - o)

def _upper_shadow(h, o, c):
    return h - max(o, c)

def _lower_shadow(l, o, c):
    return min(o, c) - l

def _is_bullish(o, c):
    return c > o

def _range(h, l):
    return h - l


# ==================================================================
# Single-bar patterns
# ==================================================================
def add_candlestick_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect single, double, and triple candlestick patterns.
    Adds binary columns (1 = pattern present, 0 = not).
    """
    df = df.copy()
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values

    n = len(df)
    body = np.abs(c - o)
    candle_range = h - l
    upper_shadow = h - np.maximum(o, c)
    lower_shadow = np.minimum(o, c) - l

    # Avoid division by zero
    candle_range_safe = np.where(candle_range == 0, 1e-10, candle_range)
    body_safe = np.where(body == 0, 1e-10, body)

    # Body ratio = body / total range
    body_ratio = body / candle_range_safe

    # --- DOJI: very small body relative to range ---
    df["pat_doji"] = (body_ratio < 0.1).astype(int)

    # --- HAMMER: small body at top, long lower shadow ---
    hammer = (
        (lower_shadow > 2 * body) &
        (upper_shadow < body * 0.5) &
        (body_ratio > 0.1) &
        (body_ratio < 0.4)
    )
    df["pat_hammer"] = hammer.astype(int)

    # --- INVERTED HAMMER: small body at bottom, long upper shadow ---
    inv_hammer = (
        (upper_shadow > 2 * body) &
        (lower_shadow < body * 0.5) &
        (body_ratio > 0.1) &
        (body_ratio < 0.4)
    )
    df["pat_inverted_hammer"] = inv_hammer.astype(int)

    # --- SHOOTING STAR: like inverted hammer but after uptrend ---
    df["pat_shooting_star"] = 0
    for i in range(3, n):
        if inv_hammer[i] and c[i-1] > c[i-2] > c[i-3]:
            df.iloc[i, df.columns.get_loc("pat_shooting_star")] = 1

    # --- MARUBOZU: body is almost the entire candle ---
    bullish_marubozu = (body_ratio > 0.9) & (c > o)
    bearish_marubozu = (body_ratio > 0.9) & (c < o)
    df["pat_bullish_marubozu"] = bullish_marubozu.astype(int)
    df["pat_bearish_marubozu"] = bearish_marubozu.astype(int)

    # --- ENGULFING patterns (2-bar) ---
    df["pat_bullish_engulfing"] = 0
    df["pat_bearish_engulfing"] = 0
    for i in range(1, n):
        # Bullish engulfing: prev bearish, current bullish, body engulfs prev
        if (c[i-1] < o[i-1] and c[i] > o[i] and
            o[i] <= c[i-1] and c[i] >= o[i-1]):
            df.iloc[i, df.columns.get_loc("pat_bullish_engulfing")] = 1
        # Bearish engulfing: prev bullish, current bearish, body engulfs prev
        if (c[i-1] > o[i-1] and c[i] < o[i] and
            o[i] >= c[i-1] and c[i] <= o[i-1]):
            df.iloc[i, df.columns.get_loc("pat_bearish_engulfing")] = 1

    # --- HARAMI (2-bar): opposite of engulfing ---
    df["pat_bullish_harami"] = 0
    df["pat_bearish_harami"] = 0
    for i in range(1, n):
        if (c[i-1] < o[i-1] and c[i] > o[i] and
            o[i] >= c[i-1] and c[i] <= o[i-1] and
            body[i] < body[i-1] * 0.5):
            df.iloc[i, df.columns.get_loc("pat_bullish_harami")] = 1
        if (c[i-1] > o[i-1] and c[i] < o[i] and
            o[i] <= c[i-1] and c[i] >= o[i-1] and
            body[i] < body[i-1] * 0.5):
            df.iloc[i, df.columns.get_loc("pat_bearish_harami")] = 1

    # --- MORNING STAR (3-bar bullish reversal) ---
    df["pat_morning_star"] = 0
    for i in range(2, n):
        if (c[i-2] < o[i-2] and                    # Day 1: bearish
            body_ratio[i-1] < 0.2 and               # Day 2: small body (star)
            c[i] > o[i] and                          # Day 3: bullish
            c[i] > (o[i-2] + c[i-2]) / 2):           # Day 3 closes above midpoint of Day 1
            df.iloc[i, df.columns.get_loc("pat_morning_star")] = 1

    # --- EVENING STAR (3-bar bearish reversal) ---
    df["pat_evening_star"] = 0
    for i in range(2, n):
        if (c[i-2] > o[i-2] and                    # Day 1: bullish
            body_ratio[i-1] < 0.2 and               # Day 2: small body (star)
            c[i] < o[i] and                          # Day 3: bearish
            c[i] < (o[i-2] + c[i-2]) / 2):           # Day 3 closes below midpoint of Day 1
            df.iloc[i, df.columns.get_loc("pat_evening_star")] = 1

    # --- THREE WHITE SOLDIERS (3 consecutive bullish with higher closes) ---
    df["pat_three_white_soldiers"] = 0
    for i in range(2, n):
        if (c[i] > o[i] and c[i-1] > o[i-1] and c[i-2] > o[i-2] and
            c[i] > c[i-1] > c[i-2] and
            body_ratio[i] > 0.5 and body_ratio[i-1] > 0.5 and body_ratio[i-2] > 0.5):
            df.iloc[i, df.columns.get_loc("pat_three_white_soldiers")] = 1

    # --- THREE BLACK CROWS (3 consecutive bearish with lower closes) ---
    df["pat_three_black_crows"] = 0
    for i in range(2, n):
        if (c[i] < o[i] and c[i-1] < o[i-1] and c[i-2] < o[i-2] and
            c[i] < c[i-1] < c[i-2] and
            body_ratio[i] > 0.5 and body_ratio[i-1] > 0.5 and body_ratio[i-2] > 0.5):
            df.iloc[i, df.columns.get_loc("pat_three_black_crows")] = 1

    return df


# ==================================================================
# Price action patterns
# ==================================================================
def add_price_action_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add price action features:
        - Higher highs / higher lows (uptrend)
        - Lower highs / lower lows (downtrend)
        - Trend strength (consecutive HH/HL or LH/LL count)
        - Support/Resistance proximity
        - Candle body and shadow ratios
    """
    df = df.copy()
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    o = df["open"].values
    n = len(df)

    # --- Higher highs / Higher lows ---
    hh = np.zeros(n, dtype=int)
    hl = np.zeros(n, dtype=int)
    lh = np.zeros(n, dtype=int)
    ll = np.zeros(n, dtype=int)

    for i in range(1, n):
        hh[i] = 1 if h[i] > h[i-1] else 0
        hl[i] = 1 if l[i] > l[i-1] else 0
        lh[i] = 1 if h[i] < h[i-1] else 0
        ll[i] = 1 if l[i] < l[i-1] else 0

    df["pa_higher_high"] = hh
    df["pa_higher_low"] = hl
    df["pa_lower_high"] = lh
    df["pa_lower_low"] = ll

    # --- Trend strength: count of consecutive HH+HL (uptrend) or LH+LL (downtrend) ---
    up_streak = np.zeros(n)
    down_streak = np.zeros(n)
    for i in range(1, n):
        if hh[i] and hl[i]:
            up_streak[i] = up_streak[i-1] + 1
        else:
            up_streak[i] = 0
        if lh[i] and ll[i]:
            down_streak[i] = down_streak[i-1] + 1
        else:
            down_streak[i] = 0

    df["pa_uptrend_strength"] = up_streak
    df["pa_downtrend_strength"] = down_streak

    # --- Candle body ratio (normalized) ---
    candle_range = h - l
    candle_range_safe = np.where(candle_range == 0, 1e-10, candle_range)
    body = np.abs(c - o)
    df["pa_body_ratio"] = body / candle_range_safe

    # --- Upper/Lower shadow ratio ---
    upper_shadow = h - np.maximum(o, c)
    lower_shadow = np.minimum(o, c) - l
    df["pa_upper_shadow_ratio"] = upper_shadow / candle_range_safe
    df["pa_lower_shadow_ratio"] = lower_shadow / candle_range_safe

    # --- Support/Resistance: distance to recent N-bar high/low ---
    for lookback in [20, 50]:
        rolling_high = pd.Series(h).rolling(lookback).max().values
        rolling_low = pd.Series(l).rolling(lookback).min().values
        price_range = rolling_high - rolling_low
        price_range_safe = np.where(price_range == 0, 1e-10, price_range)

        # Position within range (0 = at support, 1 = at resistance)
        df[f"pa_sr_position_{lookback}"] = (c - rolling_low) / price_range_safe

    # --- Price momentum (close vs open) over multiple bars ---
    for lookback in [3, 5, 10]:
        df[f"pa_momentum_{lookback}"] = (
            pd.Series(c).diff(lookback) / pd.Series(c).shift(lookback)
        )

    # --- Gap detection ---
    prev_close = df["close"].shift(1).values
    df["pa_gap_up"] = 0
    df["pa_gap_down"] = 0
    for i in range(1, n):
        if o[i] > prev_close[i]:
            df.iloc[i, df.columns.get_loc("pa_gap_up")] = 1
        if o[i] < prev_close[i]:
            df.iloc[i, df.columns.get_loc("pa_gap_down")] = 1

    return df


# ==================================================================
# Volume patterns
# ==================================================================
def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add volume-based features:
        - Volume SMA ratio (current vol vs average)
        - Volume spike detection
        - On-Balance Volume (OBV)
        - Price-Volume trend
    """
    df = df.copy()
    v = df["volume"].values
    c = df["close"].values
    n = len(df)

    # --- Volume relative to moving average ---
    vol_sma_20 = pd.Series(v).rolling(20).mean().values
    vol_sma_safe = np.where(vol_sma_20 == 0, 1, vol_sma_20)
    df["vol_ratio_20"] = v / vol_sma_safe

    # --- Volume spike (> 2x average) ---
    df["vol_spike"] = (df["vol_ratio_20"] > 2.0).astype(int)

    # --- On-Balance Volume (OBV) ---
    obv = np.zeros(n)
    for i in range(1, n):
        if c[i] > c[i-1]:
            obv[i] = obv[i-1] + v[i]
        elif c[i] < c[i-1]:
            obv[i] = obv[i-1] - v[i]
        else:
            obv[i] = obv[i-1]
    # Normalize OBV to rolling z-score
    obv_series = pd.Series(obv)
    obv_mean = obv_series.rolling(20).mean()
    obv_std = obv_series.rolling(20).std()
    obv_std_safe = obv_std.replace(0, 1)
    df["vol_obv_zscore"] = (obv_series - obv_mean) / obv_std_safe

    # --- Price-Volume trend (PVT) ---
    price_change_pct = pd.Series(c).pct_change().values
    pvt = np.zeros(n)
    for i in range(1, n):
        pvt[i] = pvt[i-1] + price_change_pct[i] * v[i]
    pvt_series = pd.Series(pvt)
    pvt_mean = pvt_series.rolling(20).mean()
    pvt_std = pvt_series.rolling(20).std().replace(0, 1)
    df["vol_pvt_zscore"] = (pvt_series - pvt_mean) / pvt_std

    return df
