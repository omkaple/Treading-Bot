"""
Risk Management
===============
Position sizing and daily loss limits for the backtester and live trading.
"""

from config import load_settings


class RiskManager:
    """
    Enforces risk rules:
        - Fixed-fraction position sizing
        - Daily max loss limit
        - Max concurrent trades
    """

    def __init__(self, initial_equity: float = None, settings: dict = None):
        if settings is None:
            settings = load_settings()

        risk_cfg = settings["risk"]
        self.equity = initial_equity or risk_cfg["initial_equity"]
        self.risk_per_trade = risk_cfg["risk_per_trade_pct"] / 100.0
        self.max_daily_loss = risk_cfg["max_daily_loss_pct"] / 100.0
        self.max_concurrent = risk_cfg["max_concurrent_trades"]

        # Track state
        self.daily_pnl = 0.0
        self.open_trades = 0
        self.daily_start_equity = self.equity

    def can_trade(self) -> bool:
        """Check if we're allowed to open a new trade."""
        # Check daily loss limit
        if self.daily_pnl <= -self.max_daily_loss * self.daily_start_equity:
            return False
        # Check concurrent trades limit
        if self.open_trades >= self.max_concurrent:
            return False
        return True

    def position_size(self, stop_loss_distance: float) -> float:
        """
        Calculate position size based on fixed-fraction risk.

        position_size = (equity × risk_%) / stop_loss_distance
        """
        if stop_loss_distance <= 0:
            return 0.0
        risk_amount = self.equity * self.risk_per_trade
        return risk_amount / stop_loss_distance

    def open_trade(self):
        """Record that a trade was opened."""
        self.open_trades += 1

    def close_trade(self, pnl: float):
        """Record a closed trade and update equity."""
        self.open_trades -= 1
        self.equity += pnl
        self.daily_pnl += pnl

    def new_day(self):
        """Reset daily counters at the start of a new trading day."""
        self.daily_pnl = 0.0
        self.daily_start_equity = self.equity
