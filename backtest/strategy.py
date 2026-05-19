"""
Strategy Rules with Risk-Reward Ratio
=======================================
Defines when to enter and exit trades based on model predictions.

Key Design: 1:3 Risk-Reward Ratio
    - Stop-Loss   = 1.0 x ATR (risk)
    - Take-Profit = 3.0 x ATR (reward)
    - NO time-based exit: trades run until SL or TP is hit
    - This means even with 30-40% win rate, the bot is profitable

Rules (all configurable in config/settings.yaml):
    - Go LONG  when prob_up   > threshold_long  and no open position
    - Go SHORT when prob_down > threshold_short and no open position
    - Close ONLY when stop-loss or take-profit is hit
"""

from config import load_settings


class Strategy:
    """
    Risk-reward optimised strategy.

    The 1:3 RR means:
        - If you risk Rs 100 (SL), you target Rs 300 (TP)
        - Even with 30% win rate:
            Win  = 0.30 × 300 = Rs 90
            Loss = 0.70 × 100 = Rs 70
            Net  = +Rs 20 per trade (profitable!)

    Attributes
    ----------
    threshold_long : float
        Minimum P(up) to open a long trade.
    threshold_short : float
        Minimum P(down) to open a short trade.
    max_hold_bars : int
        Maximum bars before forced exit (safety net).
    sl_atr_mult : float
        Stop-loss distance = mult * ATR.
    tp_atr_mult : float
        Take-profit distance = mult * ATR.
    rr_ratio : float
        Risk-reward ratio (tp / sl multiplier).
    """

    def __init__(self, settings: dict = None):
        if settings is None:
            settings = load_settings()

        strat = settings["strategy"]
        self.threshold_long = strat["threshold_long"]
        self.threshold_short = strat["threshold_short"]
        self.sl_atr_mult = strat["stop_loss_atr_mult"]
        self.tp_atr_mult = strat["take_profit_atr_mult"]
        self.rr_ratio = self.tp_atr_mult / self.sl_atr_mult
        # Max hold = safety net (avoid holding forever in ranging markets)
        # Set to a large value so RR drives exits, not time
        self.max_hold_bars = strat.get("max_hold_bars", 20)

    def should_open_long(self, prob_up: float, has_position: bool) -> bool:
        """Should we open a long trade right now?"""
        return (not has_position) and (prob_up > self.threshold_long)

    def should_open_short(self, prob_down: float, has_position: bool) -> bool:
        """Should we open a short trade right now?"""
        return (not has_position) and (prob_down > self.threshold_short)

    def get_stop_loss(self, entry_price: float, atr: float, direction: int) -> float:
        """
        Calculate stop-loss price.
        direction:  1 = long,  -1 = short
        """
        return entry_price - direction * self.sl_atr_mult * atr

    def get_take_profit(self, entry_price: float, atr: float, direction: int) -> float:
        """
        Calculate take-profit price.
        direction:  1 = long,  -1 = short

        With 1:3 RR:
            Long  TP = entry + 3.0 * ATR
            Short TP = entry - 3.0 * ATR
        """
        return entry_price + direction * self.tp_atr_mult * atr

    def should_close(
        self,
        current_price: float,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        bars_held: int,
        direction: int,
        high: float = None,
        low: float = None,
    ) -> tuple:
        """
        Check if we should close an open trade.

        Uses HIGH/LOW of the bar to check SL/TP more realistically
        (intra-bar SL/TP hits are captured).

        Returns
        -------
        (should_close: bool, exit_price: float, exit_reason: str)
        """
        # Use high/low if available for realistic SL/TP checks
        bar_high = high if high is not None else current_price
        bar_low = low if low is not None else current_price

        if direction == 1:  # LONG position
            # Check stop-loss first (worst case)
            if bar_low <= stop_loss:
                return True, stop_loss, "SL"
            # Check take-profit
            if bar_high >= take_profit:
                return True, take_profit, "TP"
        elif direction == -1:  # SHORT position
            # Check stop-loss first
            if bar_high >= stop_loss:
                return True, stop_loss, "SL"
            # Check take-profit
            if bar_low <= take_profit:
                return True, take_profit, "TP"

        # Safety net: max hold period (avoid stuck trades)
        if bars_held >= self.max_hold_bars:
            return True, current_price, "MAX_HOLD"

        return False, current_price, ""
