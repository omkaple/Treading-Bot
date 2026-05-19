"""
Risk Guard (Live Trading)
=========================
Hard safety checks that run BEFORE every live order.
This is the last line of defence against excessive risk.
"""

from config import load_settings


class RiskGuard:
    """
    Validates every order against hard limits before sending it to the broker.

    Checks:
        1. Max risk per trade (% of equity)
        2. Daily loss limit
        3. Max concurrent trades
        4. Live mode flag (blocks real trades if live_mode=false)
    """

    def __init__(self, settings: dict = None):
        if settings is None:
            settings = load_settings()

        risk_cfg = settings["risk"]
        live_cfg = settings["live"]

        self.live_mode = live_cfg["live_mode"]
        self.risk_per_trade = risk_cfg["risk_per_trade_pct"] / 100.0
        self.max_daily_loss = risk_cfg["max_daily_loss_pct"] / 100.0
        self.max_concurrent = risk_cfg["max_concurrent_trades"]

        # Running state
        self.daily_pnl = 0.0
        self.start_equity = 0.0
        self.open_count = 0

    def set_equity(self, equity: float):
        """Update current equity (call at start and after each trade)."""
        if self.start_equity == 0.0:
            self.start_equity = equity

    def check_order(
        self,
        equity: float,
        risk_amount: float,
        n_open_trades: int,
    ) -> tuple:
        """
        Validate a proposed order.

        Returns
        -------
        (allowed: bool, reason: str)
        """
        # Block real trades if not in live mode
        if not self.live_mode:
            return False, "BLOCKED: live_mode is false in config. Set to true to trade."

        # Check per-trade risk
        max_risk = equity * self.risk_per_trade
        if risk_amount > max_risk:
            return False, f"Risk ${risk_amount:.2f} exceeds max ${max_risk:.2f}"

        # Check daily loss
        if self.start_equity > 0:
            daily_loss_limit = self.start_equity * self.max_daily_loss
            if self.daily_pnl <= -daily_loss_limit:
                return False, f"Daily loss limit hit (${self.daily_pnl:.2f})"

        # Check concurrent trades
        if n_open_trades >= self.max_concurrent:
            return False, f"Max concurrent trades ({self.max_concurrent}) reached"

        return True, "OK"

    def record_trade_result(self, pnl: float):
        """Update daily PnL after a trade closes."""
        self.daily_pnl += pnl

    def new_day(self, equity: float):
        """Reset daily counters."""
        self.daily_pnl = 0.0
        self.start_equity = equity
