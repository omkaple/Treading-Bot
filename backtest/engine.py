"""
Backtesting Engine (1:3 Risk-Reward)
======================================
Walks through historical data chronologically, simulating trades
using the trained model's predictions and the strategy rules.

Key Feature: 1:3 Risk-Reward Ratio
    - Stop-Loss  = 1.0 x ATR (risk)
    - Take-Profit = 3.0 x ATR (reward)
    - SL/TP checked against HIGH/LOW for realistic fills
    - SL fill at SL price, TP fill at TP price (not close)
    - Tracks avg win, avg loss, profit factor, expectancy

Outputs:
    - Total return, Sharpe ratio, max drawdown
    - Number of trades, win rate
    - RR metrics: avg win, avg loss, profit factor
    - Full equity curve (saved to CSV)
    - Detailed trade log with exit reason (SL/TP/MAX_HOLD)
"""

import os
import numpy as np
import pandas as pd
from config import load_settings
from backtest.strategy import Strategy
from backtest.risk import RiskManager
from features.feature_builder import get_feature_columns


def run_backtest(
    df: pd.DataFrame,
    predictor,
    settings: dict = None,
) -> dict:
    """
    Run a full backtest on historical data with 1:3 RR.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered data with columns for all features + ATR.
        Should be the TEST split only (not seen during training).
    predictor : BasePredictor
        A trained model with a predict_proba(X) method.
    settings : dict, optional
        Config dict. Loaded from file if None.

    Returns
    -------
    dict with keys:
        total_return, sharpe_ratio, max_drawdown, n_trades,
        win_rate, avg_win, avg_loss, profit_factor, rr_ratio,
        equity_curve (list), trade_log (list of dicts)
    """
    if settings is None:
        settings = load_settings()

    feature_cols = get_feature_columns(settings)
    atr_col = f"atr_{settings['features']['atr_period']}"
    spread_pips = settings["costs"]["spread_pips"]
    commission = settings["costs"]["commission_per_trade"]

    # Convert spread to price units using tick_size
    tick_size = settings["instrument"].get("tick_size", 0.5)
    spread = spread_pips * tick_size

    strategy = Strategy(settings)
    risk_mgr = RiskManager(settings=settings)

    # Log the RR ratio
    rr = strategy.tp_atr_mult / strategy.sl_atr_mult
    print(f"\n  Risk-Reward Ratio: 1:{rr:.1f}")
    print(f"  SL: {strategy.sl_atr_mult}x ATR | TP: {strategy.tp_atr_mult}x ATR")

    # ----------------------------------------------------------
    # State tracking
    # ----------------------------------------------------------
    equity_curve = [risk_mgr.equity]
    trade_log = []
    position = None  # None = flat, dict = open trade
    current_day = None

    # Generate predictions for all rows at once (vectorized)
    X = df[feature_cols].values
    probs = predictor.predict_proba(X)

    # ----------------------------------------------------------
    # Walk through each bar
    # ----------------------------------------------------------
    for i in range(len(df)):
        row = df.iloc[i]
        price = row["close"]
        high = row["high"]
        low = row["low"]
        atr = row[atr_col]
        prob_up = probs[i, 1]
        prob_down = probs[i, 0]
        timestamp = row["timestamp"]

        # Reset daily PnL at start of new day
        day = timestamp.date() if hasattr(timestamp, "date") else None
        if day and day != current_day:
            risk_mgr.new_day()
            current_day = day

        # ----- Check if we should CLOSE an open position -----
        if position is not None:
            position["bars_held"] += 1

            should_close, exit_price, exit_reason = strategy.should_close(
                current_price=price,
                entry_price=position["entry_price"],
                stop_loss=position["stop_loss"],
                take_profit=position["take_profit"],
                bars_held=position["bars_held"],
                direction=position["direction"],
                high=high,
                low=low,
            )

            if should_close:
                # Calculate PnL using actual exit price (SL/TP level)
                raw_pnl = (exit_price - position["entry_price"]) * position["direction"]
                # Subtract spread (paid on entry) and commission
                trade_pnl = (raw_pnl - spread) * position["size"] - commission

                risk_mgr.close_trade(trade_pnl)

                trade_log.append(
                    {
                        "entry_time": position["entry_time"],
                        "exit_time": timestamp,
                        "direction": "LONG" if position["direction"] == 1 else "SHORT",
                        "entry_price": position["entry_price"],
                        "exit_price": exit_price,
                        "stop_loss": position["stop_loss"],
                        "take_profit": position["take_profit"],
                        "pnl": trade_pnl,
                        "bars_held": position["bars_held"],
                        "exit_reason": exit_reason,
                    }
                )
                position = None

        # ----- Check if we should OPEN a new position -----
        if position is None and risk_mgr.can_trade():
            direction = 0

            if strategy.should_open_long(prob_up, has_position=False):
                direction = 1
            elif strategy.should_open_short(prob_down, has_position=False):
                direction = -1

            if direction != 0:
                sl = strategy.get_stop_loss(price, atr, direction)
                tp = strategy.get_take_profit(price, atr, direction)
                sl_distance = abs(price - sl)
                size = risk_mgr.position_size(sl_distance)

                position = {
                    "entry_time": timestamp,
                    "entry_price": price,
                    "direction": direction,
                    "stop_loss": sl,
                    "take_profit": tp,
                    "size": size,
                    "bars_held": 0,
                }
                risk_mgr.open_trade()

        equity_curve.append(risk_mgr.equity)

    # ----- Close any remaining open position at the last price -----
    if position is not None:
        price = df.iloc[-1]["close"]
        raw_pnl = (price - position["entry_price"]) * position["direction"]
        trade_pnl = (raw_pnl - spread) * position["size"] - commission
        risk_mgr.close_trade(trade_pnl)
        trade_log.append(
            {
                "entry_time": position["entry_time"],
                "exit_time": df.iloc[-1]["timestamp"],
                "direction": "LONG" if position["direction"] == 1 else "SHORT",
                "entry_price": position["entry_price"],
                "exit_price": price,
                "stop_loss": position["stop_loss"],
                "take_profit": position["take_profit"],
                "pnl": trade_pnl,
                "bars_held": position["bars_held"],
                "exit_reason": "END",
            }
        )

    # ----------------------------------------------------------
    # Compute summary metrics
    # ----------------------------------------------------------
    initial_eq = settings["risk"]["initial_equity"]
    final_eq = risk_mgr.equity
    total_return = (final_eq - initial_eq) / initial_eq

    # Sharpe ratio (annualised, assuming 5-min bars, ~252 trading days)
    eq_series = pd.Series(equity_curve)
    returns = eq_series.pct_change().dropna()
    if len(returns) > 1 and returns.std() > 0:
        bars_per_year = 252 * 24 * 12
        sharpe = (returns.mean() / returns.std()) * np.sqrt(bars_per_year)
    else:
        sharpe = 0.0

    # Max drawdown
    running_max = eq_series.cummax()
    drawdown = (eq_series - running_max) / running_max
    max_dd = drawdown.min()

    # Win rate
    n_trades = len(trade_log)
    n_wins = sum(1 for t in trade_log if t["pnl"] > 0)
    win_rate = n_wins / n_trades if n_trades > 0 else 0.0

    # RR metrics
    wins = [t["pnl"] for t in trade_log if t["pnl"] > 0]
    losses = [abs(t["pnl"]) for t in trade_log if t["pnl"] <= 0]
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    profit_factor = sum(wins) / sum(losses) if losses and sum(losses) > 0 else float("inf")

    # Expectancy = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)
    expectancy = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)

    # Exit reason counts
    sl_exits = sum(1 for t in trade_log if t.get("exit_reason") == "SL")
    tp_exits = sum(1 for t in trade_log if t.get("exit_reason") == "TP")
    hold_exits = sum(1 for t in trade_log if t.get("exit_reason") == "MAX_HOLD")

    results = {
        "total_return": total_return,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "n_trades": n_trades,
        "n_wins": n_wins,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": profit_factor,
        "expectancy": expectancy,
        "rr_ratio": rr,
        "final_equity": final_eq,
        "equity_curve": equity_curve,
        "trade_log": trade_log,
        "sl_exits": sl_exits,
        "tp_exits": tp_exits,
        "hold_exits": hold_exits,
    }

    # Print summary
    print("\n" + "=" * 55)
    print("  BACKTEST RESULTS (1:3 Risk-Reward)")
    print("=" * 55)
    print(f"  Initial equity:  Rs {initial_eq:>12,.0f}")
    print(f"  Final equity:    Rs {final_eq:>12,.0f}")
    print(f"  Total return:    {total_return:>12.2%}")
    print(f"  Sharpe ratio:    {sharpe:>12.2f}")
    print(f"  Max drawdown:    {max_dd:>12.2%}")
    print("-" * 55)
    print(f"  Total trades:    {n_trades:>12}")
    print(f"  Win rate:        {win_rate:>12.1%}")
    print(f"  Avg win:         Rs {avg_win:>10,.0f}")
    print(f"  Avg loss:        Rs {avg_loss:>10,.0f}")
    print(f"  Profit factor:   {profit_factor:>12.2f}")
    print(f"  Expectancy/trade:Rs {expectancy:>10,.0f}")
    print("-" * 55)
    print(f"  Exits via TP:    {tp_exits:>12}  ({tp_exits/n_trades*100:.0f}%)" if n_trades else "")
    print(f"  Exits via SL:    {sl_exits:>12}  ({sl_exits/n_trades*100:.0f}%)" if n_trades else "")
    print(f"  Exits via Hold:  {hold_exits:>12}  ({hold_exits/n_trades*100:.0f}%)" if n_trades else "")
    print("=" * 55)

    return results
