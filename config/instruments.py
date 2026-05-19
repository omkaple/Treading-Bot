"""
Instrument Presets — Delta Exchange India
==========================================
Ready-to-use configurations for crypto perpetual futures
on Delta Exchange India.

Supported:
    - BTC/USD Perpetual
    - ETH/USD Perpetual
    - SOL/USD Perpetual
    - XRP/USD Perpetual
    - BNB/USD Perpetual
    - And more...

Usage:
    from config.instruments import PRESETS, get_preset
    preset = get_preset("BTCUSD")
    preset = get_preset("ETHUSD")
"""

# =================================================================
# Pre-built instrument presets (Delta Exchange India)
# =================================================================
PRESETS = {
    # ---- Major Crypto Perpetual Futures ----
    "BTCUSD": {
        "name": "BTCUSD",
        "symbol": "BTCUSD",
        "product_id": 27,
        "asset_class": "crypto",
        "contract_type": "perpetual_futures",
        "tick_size": 0.5,
        "contract_size": 1,
        "settling_asset": "INR",
        "max_leverage": 100,
        "typical_price": 95000,
        "description": "Bitcoin / USD Perpetual",
    },
    "ETHUSD": {
        "name": "ETHUSD",
        "symbol": "ETHUSD",
        "product_id": 139,
        "asset_class": "crypto",
        "contract_type": "perpetual_futures",
        "tick_size": 0.05,
        "contract_size": 1,
        "settling_asset": "INR",
        "max_leverage": 100,
        "typical_price": 3500,
        "description": "Ethereum / USD Perpetual",
    },
    "SOLUSD": {
        "name": "SOLUSD",
        "symbol": "SOLUSD",
        "product_id": 659,
        "asset_class": "crypto",
        "contract_type": "perpetual_futures",
        "tick_size": 0.01,
        "contract_size": 1,
        "settling_asset": "INR",
        "max_leverage": 50,
        "typical_price": 180,
        "description": "Solana / USD Perpetual",
    },
    "XRPUSD": {
        "name": "XRPUSD",
        "symbol": "XRPUSD",
        "product_id": 280,
        "asset_class": "crypto",
        "contract_type": "perpetual_futures",
        "tick_size": 0.0001,
        "contract_size": 1,
        "settling_asset": "INR",
        "max_leverage": 50,
        "typical_price": 2.30,
        "description": "Ripple / USD Perpetual",
    },
    "BNBUSD": {
        "name": "BNBUSD",
        "symbol": "BNBUSD",
        "product_id": 406,
        "asset_class": "crypto",
        "contract_type": "perpetual_futures",
        "tick_size": 0.01,
        "contract_size": 1,
        "settling_asset": "INR",
        "max_leverage": 50,
        "typical_price": 650,
        "description": "Binance Coin / USD Perpetual",
    },
    "DOGEUSD": {
        "name": "DOGEUSD",
        "symbol": "DOGEUSD",
        "product_id": 490,
        "asset_class": "crypto",
        "contract_type": "perpetual_futures",
        "tick_size": 0.00001,
        "contract_size": 1,
        "settling_asset": "INR",
        "max_leverage": 50,
        "typical_price": 0.18,
        "description": "Dogecoin / USD Perpetual",
    },
    "AVAXUSD": {
        "name": "AVAXUSD",
        "symbol": "AVAXUSD",
        "product_id": 561,
        "asset_class": "crypto",
        "contract_type": "perpetual_futures",
        "tick_size": 0.01,
        "contract_size": 1,
        "settling_asset": "INR",
        "max_leverage": 50,
        "typical_price": 40,
        "description": "Avalanche / USD Perpetual",
    },
    "MATICUSD": {
        "name": "MATICUSD",
        "symbol": "MATICUSD",
        "product_id": 557,
        "asset_class": "crypto",
        "contract_type": "perpetual_futures",
        "tick_size": 0.0001,
        "contract_size": 1,
        "settling_asset": "INR",
        "max_leverage": 50,
        "typical_price": 0.60,
        "description": "Polygon / USD Perpetual",
    },
    "LINKUSD": {
        "name": "LINKUSD",
        "symbol": "LINKUSD",
        "product_id": 407,
        "asset_class": "crypto",
        "contract_type": "perpetual_futures",
        "tick_size": 0.001,
        "contract_size": 1,
        "settling_asset": "INR",
        "max_leverage": 50,
        "typical_price": 16,
        "description": "Chainlink / USD Perpetual",
    },
    "ADAUSD": {
        "name": "ADAUSD",
        "symbol": "ADAUSD",
        "product_id": 408,
        "asset_class": "crypto",
        "contract_type": "perpetual_futures",
        "tick_size": 0.0001,
        "contract_size": 1,
        "settling_asset": "INR",
        "max_leverage": 50,
        "typical_price": 0.75,
        "description": "Cardano / USD Perpetual",
    },
}


def get_preset(name: str) -> dict:
    """Get instrument preset by name (case-insensitive)."""
    key = name.upper()
    if key not in PRESETS:
        available = ", ".join(sorted(PRESETS.keys()))
        raise ValueError(
            f"Unknown instrument '{name}'. "
            f"Available presets: {available}"
        )
    return PRESETS[key]


def list_presets() -> None:
    """Print all available instrument presets."""
    print(f"\n{'Name':14s} {'Type':20s} {'Price':>10s}  Description")
    print("-" * 70)
    for name, p in sorted(PRESETS.items()):
        print(f"{name:14s} {p['contract_type']:20s} ${p['typical_price']:>10,.2f}  {p['description']}")
    print()


def get_spread_for_asset(asset_class: str, tick_size: float, typical_price: float) -> float:
    """
    Calculate appropriate spread in price units for an asset class.
    This makes the backtest realistic for each instrument type.
    """
    if asset_class == "crypto":
        # Crypto perpetuals: spread depends on liquidity
        if typical_price > 10000:
            return tick_size * 2       # BTC: tight spread
        elif typical_price > 100:
            return tick_size * 3       # ETH, SOL, BNB
        elif typical_price > 1:
            return tick_size * 5       # XRP, ADA, LINK
        else:
            return tick_size * 10      # DOGE, MATIC
    else:
        return typical_price * 0.0001  # 1 bps default
