"""
Synthetic Data Generator (Learnable Patterns)
==============================================
Generates data with CLEAR regime-based patterns that technical
indicators can detect, so the model can learn real edges.

Pattern types embedded:
    1. Strong trend regimes (detectable by MACD, ADX, MA crossovers)
    2. Mean-reversion after extremes (detectable by RSI, Stochastic)
    3. Breakouts from consolidation (detectable by Bollinger Bands, ATR)
    4. Volume-price confirmation (detectable by OBV, MFI)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_synthetic_candles(
    n_bars: int = 15000,
    pair: str = "USDINR",
    granularity_minutes: int = 5,
    start_price: float = 84.50,
    volatility: float = 0.0002,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic candles with strong learnable patterns."""
    rng = np.random.default_rng(seed)

    # Generate timestamps (skip weekends)
    timestamps = []
    current_time = datetime(2024, 1, 2, 0, 0, 0)
    while len(timestamps) < n_bars:
        if current_time.weekday() < 5:
            timestamps.append(current_time)
        current_time += timedelta(minutes=granularity_minutes)
        if current_time.weekday() == 5:
            current_time += timedelta(days=2)
            current_time = current_time.replace(hour=0, minute=0, second=0)
    timestamps = timestamps[:n_bars]

    # --- Build price series with clear regimes ---
    prices = np.zeros(n_bars)
    prices[0] = start_price

    regime = 0          # 0=range, 1=strong_up, 2=strong_down
    regime_len = 0
    next_switch = rng.integers(80, 250)
    vol_state = volatility

    for i in range(1, n_bars):
        regime_len += 1

        # Switch regime
        if regime_len >= next_switch:
            old_regime = regime
            # After strong trend, often reverse or range
            if old_regime == 1:
                regime = rng.choice([0, 2], p=[0.4, 0.6])
            elif old_regime == 2:
                regime = rng.choice([0, 1], p=[0.4, 0.6])
            else:
                regime = rng.choice([1, 2], p=[0.5, 0.5])
            regime_len = 0
            next_switch = rng.integers(60, 300)

        # Volatility clustering
        vol_state = 0.85 * vol_state + 0.15 * volatility
        if regime_len < 10:  # Volatility spike at regime change
            vol_state *= 1.5

        # Generate return based on regime
        if regime == 0:  # Ranging / mean-reverting
            mean_level = prices[max(0, i-50):i].mean() if i > 50 else start_price
            reversion = 0.002 * (mean_level - prices[i-1]) / prices[i-1]
            noise = rng.normal(0, vol_state)
            ret = reversion + noise
        elif regime == 1:  # Strong uptrend
            drift = 0.00012  # Clear positive drift
            noise = rng.normal(0, vol_state * 0.6)  # Lower noise in trends
            ret = drift + noise
        else:  # Strong downtrend
            drift = -0.00012
            noise = rng.normal(0, vol_state * 0.6)
            ret = drift + noise

        prices[i] = prices[i-1] * (1 + ret)

    # Build OHLCV
    rows = []
    for i in range(n_bars):
        close = prices[i]
        bar_vol = abs(rng.normal(0, volatility * 1.0))

        # Realistic OHLC
        high = close * (1 + abs(rng.normal(0, bar_vol)))
        low = close * (1 - abs(rng.normal(0, bar_vol)))
        open_price = low + rng.random() * (high - low)

        high = max(high, open_price, close)
        low = min(low, open_price, close)

        # Volume correlates with price movement (bigger moves = more volume)
        price_change = abs(prices[i] - prices[max(0, i-1)]) / prices[max(0, i-1)]
        base_vol = 800 + int(price_change * 500000)  # More volume on big moves
        hour = timestamps[i].hour
        if 9 <= hour <= 15:
            base_vol = int(base_vol * 2.5)
        elif 6 <= hour <= 9:
            base_vol = int(base_vol * 1.5)
        volume = max(100, int(rng.poisson(base_vol)))

        rows.append({
            "timestamp": timestamps[i],
            "open": round(open_price, 5),
            "high": round(high, 5),
            "low": round(low, 5),
            "close": round(close, 5),
            "volume": volume,
        })

    df = pd.DataFrame(rows)
    print(
        f"Generated {len(df)} synthetic {pair} candles "
        f"({timestamps[0].date()} -> {timestamps[-1].date()})"
    )
    return df


if __name__ == "__main__":
    df = generate_synthetic_candles()
    print(df.head(10))
    print(f"\nShape: {df.shape}")
    print(f"Price range: {df['close'].min():.5f} - {df['close'].max():.5f}")
