"""
Analysis & Plotting
===================
Post-hoc analysis of backtest and live trading results.

Produces:
    - Equity curve plot
    - Return distribution histogram
    - Win rate by hour of day
    - Backtest vs live comparison table
"""

import os
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from config import load_settings


def load_trade_log(source: str = None, settings: dict = None) -> pd.DataFrame:
    """
    Load trade log from the SQLite database.

    Parameters
    ----------
    source : str, optional
        Filter by source: "backtest", "live", or None for all.
    """
    if settings is None:
        settings = load_settings()

    db_path = settings["monitoring"]["trade_log_db"]
    if not os.path.exists(db_path):
        print(f"Trade log not found at {db_path}")
        return pd.DataFrame()

    conn = sqlite3.connect(db_path)
    if source:
        df = pd.read_sql_query(
            "SELECT * FROM trade_log WHERE source = ? ORDER BY timestamp",
            conn,
            params=(source,),
        )
    else:
        df = pd.read_sql_query(
            "SELECT * FROM trade_log ORDER BY timestamp", conn
        )
    conn.close()

    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    return df


def plot_equity_curve(equity_curve: list, save_path: str = None):
    """
    Plot the equity curve from a backtest.

    Parameters
    ----------
    equity_curve : list of float
        Equity values at each time step.
    save_path : str, optional
        If provided, save the plot to this file path.
    """
    plt.figure(figsize=(12, 5))
    plt.plot(equity_curve, linewidth=1.2, color="#2196F3")
    plt.fill_between(
        range(len(equity_curve)),
        equity_curve,
        alpha=0.15,
        color="#2196F3",
    )
    plt.title("Equity Curve", fontsize=14, fontweight="bold")
    plt.xlabel("Bar")
    plt.ylabel("Equity ($)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Equity curve saved to {save_path}")
    plt.show()


def plot_return_distribution(trade_log: pd.DataFrame, save_path: str = None):
    """Plot histogram of trade PnLs."""
    if trade_log.empty or "pnl" not in trade_log.columns:
        print("No trade data to plot.")
        return

    plt.figure(figsize=(10, 5))
    wins = trade_log[trade_log["pnl"] > 0]["pnl"]
    losses = trade_log[trade_log["pnl"] <= 0]["pnl"]

    plt.hist(wins, bins=30, alpha=0.7, color="#4CAF50", label=f"Wins ({len(wins)})")
    plt.hist(losses, bins=30, alpha=0.7, color="#F44336", label=f"Losses ({len(losses)})")
    plt.axvline(x=0, color="black", linestyle="--", linewidth=0.8)
    plt.title("PnL Distribution", fontsize=14, fontweight="bold")
    plt.xlabel("PnL ($)")
    plt.ylabel("Count")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_win_rate_by_hour(trade_log: pd.DataFrame, save_path: str = None):
    """Bar chart of win rate grouped by hour of day."""
    if trade_log.empty:
        print("No trade data.")
        return

    df = trade_log.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["win"] = (df["pnl"] > 0).astype(int)

    hourly = df.groupby("hour")["win"].agg(["mean", "count"]).reset_index()
    hourly.columns = ["hour", "win_rate", "n_trades"]

    fig, ax1 = plt.subplots(figsize=(12, 5))

    # Win rate bars
    bars = ax1.bar(hourly["hour"], hourly["win_rate"], color="#2196F3", alpha=0.7)
    ax1.set_xlabel("Hour of Day (UTC)")
    ax1.set_ylabel("Win Rate", color="#2196F3")
    ax1.set_ylim(0, 1)
    ax1.axhline(y=0.5, color="grey", linestyle="--", alpha=0.5)

    # Trade count line
    ax2 = ax1.twinx()
    ax2.plot(hourly["hour"], hourly["n_trades"], "o-", color="#FF9800", linewidth=1.5)
    ax2.set_ylabel("# Trades", color="#FF9800")

    plt.title("Win Rate by Hour of Day", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.show()


def print_comparison(settings: dict = None):
    """Print a table comparing backtest vs live performance."""
    bt = load_trade_log(source="backtest", settings=settings)
    lv = load_trade_log(source="live", settings=settings)

    def _stats(df, name):
        if df.empty:
            return {"source": name, "trades": 0, "win_rate": 0, "avg_pnl": 0, "total_pnl": 0}
        return {
            "source": name,
            "trades": len(df),
            "win_rate": (df["pnl"] > 0).mean(),
            "avg_pnl": df["pnl"].mean(),
            "total_pnl": df["pnl"].sum(),
        }

    stats = pd.DataFrame([_stats(bt, "Backtest"), _stats(lv, "Live")])
    print("\n=== Backtest vs Live Comparison ===")
    print(stats.to_string(index=False))
    return stats
