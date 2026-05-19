"""
Feature Builder (Enhanced)
==========================
Combines ALL indicators (basic + advanced + patterns + volume)
into a single feature matrix ready for ML.

This builder is instrument-agnostic -- works on any stock, currency,
or commodity as long as the input has OHLCV columns.

Usage:
    from features.feature_builder import build_features
    features_df = build_features(candles_df)
"""

import pandas as pd
from config import load_settings
from features.indicators import (
    add_log_returns,
    add_sma,
    add_ema,
    add_rsi,
    add_atr,
    add_bollinger_bands,
    add_volatility,
    add_time_features,
)
from features.advanced_indicators import add_all_advanced_indicators
from features.patterns import (
    add_candlestick_patterns,
    add_price_action_features,
    add_volume_features,
)
from features.sequence_builder import (
    add_lag_features,
    add_rolling_stats,
    add_return_based_features,
    get_timeseries_feature_columns,
)


def build_features(df: pd.DataFrame, settings: dict = None) -> pd.DataFrame:
    """
    Take a raw candles DataFrame and add ALL feature columns.

    Steps:
        1. Basic indicators (SMA, EMA, RSI, ATR, BB, volatility)
        2. Advanced indicators (MACD, Stochastic, ADX, CCI, etc.)
        3. Candlestick patterns (13 patterns)
        4. Price action features (trend, S/R, momentum)
        5. Volume features (OBV, PVT, spikes)
        6. Time features (cyclical hour/day)
        7. Drop NaN rows

    Parameters
    ----------
    df : pd.DataFrame
        Raw candles with columns: timestamp, open, high, low, close, volume
    settings : dict, optional
        Loaded settings dict. If None, loads from file.

    Returns
    -------
    pd.DataFrame
        Original columns + all feature columns, NaN rows dropped.
    """
    if settings is None:
        settings = load_settings()

    feat_cfg = settings["features"]
    df = df.copy()

    # --- 1. Basic indicators ---
    df = add_log_returns(df, periods=feat_cfg["log_return_periods"])
    df = add_sma(df, period=feat_cfg["sma_short"])
    df = add_sma(df, period=feat_cfg["sma_long"])
    df = add_ema(df, period=feat_cfg["ema_period"])
    df = add_rsi(df, period=feat_cfg["rsi_period"])
    df = add_atr(df, period=feat_cfg["atr_period"])
    df = add_bollinger_bands(df, period=feat_cfg["bb_period"], num_std=feat_cfg["bb_std"])
    df = add_volatility(df, period=feat_cfg["volatility_period"])

    # --- 2. Advanced indicators ---
    df = add_all_advanced_indicators(df)

    # --- 3. Candlestick patterns ---
    df = add_candlestick_patterns(df)

    # --- 4. Price action features ---
    df = add_price_action_features(df)

    # --- 5. Volume features ---
    df = add_volume_features(df)

    # --- 6. Time features ---
    df = add_time_features(df)

    # --- 7. Time-series features (lag, rolling stats, momentum) ---
    # These features capture temporal patterns that LSTM/GRU models use
    df = add_return_based_features(df)

    # --- 8. Drop NaN rows created by rolling windows ---
    initial_len = len(df)
    df = df.dropna().reset_index(drop=True)
    dropped = initial_len - len(df)
    print(f"Features built. Dropped {dropped} NaN rows. Final shape: {df.shape}")

    return df


def get_feature_columns(settings: dict = None) -> list:
    """
    Return the list of column names used as ML features.

    This is the SINGLE SOURCE OF TRUTH -- update this if you add features.
    All features are scale-invariant or normalized, so they work
    across any instrument (stock, currency, commodity).
    """
    if settings is None:
        settings = load_settings()

    feat_cfg = settings["features"]
    columns = []

    # --- Basic indicators ---
    for p in feat_cfg["log_return_periods"]:
        columns.append(f"log_return_{p}")
    columns += [
        f"sma_{feat_cfg['sma_short']}",
        f"sma_{feat_cfg['sma_long']}",
        f"ema_{feat_cfg['ema_period']}",
        f"rsi_{feat_cfg['rsi_period']}",
        f"atr_{feat_cfg['atr_period']}",
        "bb_upper", "bb_lower", "bb_width",
        f"volatility_{feat_cfg['volatility_period']}",
    ]

    # --- Advanced indicators ---
    columns += [
        "macd_line", "macd_signal", "macd_histogram", "macd_normalized",
        "stoch_k", "stoch_d",
        "williams_r",
        "cci",
        "adx", "plus_di", "minus_di", "di_diff",
        "roc_5", "roc_10", "roc_20",
        "mfi",
        "price_vs_sma_10", "price_vs_sma_20", "price_vs_sma_50",
        "ma_cross_10_20", "ma_cross_10_50", "ma_cross_20_50",
    ]

    # --- Candlestick patterns ---
    columns += [
        "pat_doji",
        "pat_hammer", "pat_inverted_hammer", "pat_shooting_star",
        "pat_bullish_marubozu", "pat_bearish_marubozu",
        "pat_bullish_engulfing", "pat_bearish_engulfing",
        "pat_bullish_harami", "pat_bearish_harami",
        "pat_morning_star", "pat_evening_star",
        "pat_three_white_soldiers", "pat_three_black_crows",
    ]

    # --- Price action ---
    columns += [
        "pa_higher_high", "pa_higher_low", "pa_lower_high", "pa_lower_low",
        "pa_uptrend_strength", "pa_downtrend_strength",
        "pa_body_ratio", "pa_upper_shadow_ratio", "pa_lower_shadow_ratio",
        "pa_sr_position_20", "pa_sr_position_50",
        "pa_momentum_3", "pa_momentum_5", "pa_momentum_10",
        "pa_gap_up", "pa_gap_down",
    ]

    # --- Volume ---
    columns += [
        "vol_ratio_20", "vol_spike",
        "vol_obv_zscore", "vol_pvt_zscore",
    ]

    # --- Time ---
    columns += ["hour_sin", "hour_cos", "day_sin", "day_cos"]

    # --- Time-series features (momentum, mean-reversion, volatility) ---
    columns += get_timeseries_feature_columns(settings)

    return columns
