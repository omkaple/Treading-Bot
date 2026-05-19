"""
Meta-Features: Microstructural + Entropy + VPIN
=================================================
Advanced features designed to push accuracy from 51% to 70%+
by measuring market "quality" before entering trades.

Features:
    - Shannon Entropy: Measures market order vs chaos
    - VPIN: Volume-Synchronized Probability of Informed Trading
    - Bid-Ask Spread Proxy: Volatility-based spread estimate
    - Price Sequence Complexity: Lempel-Ziv complexity
    - Market Regime: HMM-free regime detection via vol clustering
"""

import numpy as np
import pandas as pd


def _shannon_entropy(series, bins=10):
    """Calculate Shannon entropy of a price series."""
    if len(series) < 2:
        return 0.0
    counts, _ = np.histogram(series, bins=bins)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))


def _lempel_ziv_complexity(binary_seq):
    """
    Estimate Lempel-Ziv complexity of a binary sequence.
    Higher = more random/unpredictable market.
    """
    n = len(binary_seq)
    if n == 0:
        return 0.0
    s = ''.join(map(str, binary_seq))
    i, k, l = 0, 1, 1
    c = 1
    while True:
        if s[i:i + k] not in s[0:l]:
            c += 1
            i += k
            if i + 1 > n:
                break
            l = i
            k = 1
        else:
            k += 1
            if i + k > n:
                break
    # Normalize by theoretical maximum
    b = max(n / np.log2(max(n, 2)), 1)
    return c / b


def add_entropy_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add Shannon Entropy features to measure market predictability.

    When entropy is LOW  -> market is ordered (trending) -> TRADE
    When entropy is HIGH -> market is chaotic (random)   -> SKIP
    """
    df = df.copy()
    close = df["close"].values
    returns = np.diff(np.log(np.maximum(close, 1e-10)))
    returns = np.insert(returns, 0, 0.0)

    # Rolling Shannon Entropy of returns
    for window in [20, 50]:
        entropy_vals = np.full(len(df), np.nan)
        for i in range(window, len(df)):
            entropy_vals[i] = _shannon_entropy(returns[i - window:i])
        df[f"entropy_{window}"] = entropy_vals

    # Entropy ratio (short/long) -- spikes when regime changes
    if "entropy_20" in df.columns and "entropy_50" in df.columns:
        df["entropy_ratio"] = df["entropy_20"] / df["entropy_50"].replace(0, 1e-10)

    # Rolling Lempel-Ziv complexity (binary: up=1, down=0)
    binary_returns = (returns > 0).astype(int)
    lz_vals = np.full(len(df), np.nan)
    for i in range(30, len(df)):
        lz_vals[i] = _lempel_ziv_complexity(binary_returns[i - 30:i])
    df["lz_complexity_30"] = lz_vals

    return df


def add_vpin_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add VPIN (Volume-Synchronized Probability of Informed Trading).

    VPIN measures order flow toxicity -- high VPIN means informed
    traders are active, which can predict large moves.

    Since we don't have tick data, we use the BVC (Bulk Volume
    Classification) approximation.
    """
    df = df.copy()
    close = df["close"].values
    volume = df["volume"].values

    # BVC approximation: classify volume as buy/sell using close position
    high = df["high"].values
    low = df["low"].values
    price_range = high - low
    price_range = np.where(price_range == 0, 1e-10, price_range)

    # Fraction of bar that was "buying" (close near high = more buying)
    buy_fraction = (close - low) / price_range
    buy_volume = volume * buy_fraction
    sell_volume = volume * (1 - buy_fraction)

    # VPIN = |buy_vol - sell_vol| / total_vol (rolling)
    for window in [20, 50]:
        buy_sum = pd.Series(buy_volume).rolling(window).sum()
        sell_sum = pd.Series(sell_volume).rolling(window).sum()
        total_sum = pd.Series(volume).rolling(window).sum().replace(0, 1e-10)
        df[f"vpin_{window}"] = np.abs(buy_sum - sell_sum) / total_sum

    # Order flow imbalance (signed version)
    for window in [10, 30]:
        buy_sum = pd.Series(buy_volume).rolling(window).sum()
        sell_sum = pd.Series(sell_volume).rolling(window).sum()
        total_sum = (buy_sum + sell_sum).replace(0, 1e-10)
        df[f"ofi_{window}"] = (buy_sum - sell_sum) / total_sum

    return df


def add_microstructure_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add bid-ask spread proxy and other microstructural features.
    """
    df = df.copy()
    high = df["high"].values
    low = df["low"].values
    close = df["close"].values

    # Corwin-Schultz spread estimator (from high-low prices)
    # S = 2(e^alpha - 1) / (1 + e^alpha)
    log_hl = np.log(np.maximum(high, 1e-10) / np.maximum(low, 1e-10))
    log_hl_sq = log_hl ** 2

    spread_vals = np.full(len(df), np.nan)
    for i in range(2, len(df)):
        beta = log_hl_sq[i - 1] + log_hl_sq[i]
        gamma = np.log(
            np.maximum(max(high[i - 1], high[i]), 1e-10) /
            np.maximum(min(low[i - 1], low[i]), 1e-10)
        ) ** 2
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / (3 - 2 * np.sqrt(2))
        alpha -= np.sqrt(gamma / (3 - 2 * np.sqrt(2)))
        alpha = max(alpha, 0)
        spread_vals[i] = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))

    df["spread_proxy"] = spread_vals

    # Rolling spread volatility (regime detection)
    df["spread_vol_20"] = pd.Series(spread_vals).rolling(20).std()

    # Amihud illiquidity ratio (price impact per unit volume)
    returns = np.abs(np.diff(np.log(np.maximum(close, 1e-10))))
    returns = np.insert(returns, 0, 0.0)
    volume = df["volume"].values
    amihud = returns / np.where(volume > 0, volume, 1e-10)
    df["amihud_20"] = pd.Series(amihud).rolling(20).mean()

    return df


def add_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect market regimes without HMM (using vol clustering + trend strength).
    """
    df = df.copy()
    close = df["close"]
    returns = close.pct_change()

    # Regime: trending vs mean-reverting (via autocorrelation of returns)
    for window in [30, 60]:
        autocorr = returns.rolling(window).apply(
            lambda x: x.autocorr(lag=1) if len(x) > 1 else 0, raw=False
        )
        df[f"regime_autocorr_{window}"] = autocorr

    # Regime: high-vol vs low-vol (vol percentile rank)
    vol_20 = returns.rolling(20).std()
    df["vol_regime_rank"] = vol_20.rolling(100).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) > 0 else 0.5,
        raw=False,
    )

    # Trend strength: R-squared of linear regression on close
    for window in [20, 50]:
        r2_vals = np.full(len(df), np.nan)
        x = np.arange(window)
        for i in range(window, len(df)):
            y = close.iloc[i - window:i].values
            if np.std(y) > 0:
                corr = np.corrcoef(x, y)[0, 1]
                r2_vals[i] = corr ** 2
            else:
                r2_vals[i] = 0.0
        df[f"trend_r2_{window}"] = r2_vals

    return df


def _get_weights(d, size):
    """Calculate fractional differentiation weights."""
    w = [1.]
    for k in range(1, size):
        w.append(-w[-1] / k * (d - k + 1))
    return np.array(w[::-1])

def add_fractional_diff(df: pd.DataFrame, d: float = 0.4, window: int = 10) -> pd.DataFrame:
    """
    Fractionally differentiate close prices.
    Preserves memory better than standard integer differencing.
    """
    df = df.copy()
    close = df["close"].values
    n = len(close)
    frac_diff = np.full(n, np.nan)
    
    weights = _get_weights(d, window)
    
    for i in range(window - 1, n):
        frac_diff[i] = np.dot(weights, close[i - window + 1:i + 1])
        
    df["frac_diff_close"] = frac_diff
    return df

def add_all_meta_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all meta-features in one call."""
    print("  Adding entropy features...")
    df = add_entropy_features(df)
    print("  Adding VPIN features...")
    df = add_vpin_features(df)
    print("  Adding microstructure features...")
    df = add_microstructure_features(df)
    print("  Adding regime features...")
    df = add_regime_features(df)
    print("  Adding fractional differentiation...")
    df = add_fractional_diff(df)
    return df


def get_meta_feature_columns() -> list:
    """Return list of all meta-feature column names."""
    return [
        # Entropy
        "entropy_20", "entropy_50", "entropy_ratio", "lz_complexity_30",
        # VPIN
        "vpin_20", "vpin_50", "ofi_10", "ofi_30",
        # Microstructure
        "spread_proxy", "spread_vol_20", "amihud_20",
        # Regime
        "regime_autocorr_30", "regime_autocorr_60",
        "vol_regime_rank", "trend_r2_20", "trend_r2_50",
        # Fractional Diff
        "frac_diff_close",
    ]
