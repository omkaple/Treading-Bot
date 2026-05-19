"""
Trade Logger
============
Logs every trade action to a SQLite database for post-hoc analysis.

Fields logged:
    timestamp, pair, direction, entry_price, exit_price, pnl,
    signal, prob_up, prob_down, source (backtest / live)
"""

import os
import sqlite3
from datetime import datetime, timezone
from config import load_settings


class TradeLogger:
    """Append-only trade log backed by SQLite."""

    def __init__(self, settings: dict = None, source: str = "live"):
        if settings is None:
            settings = load_settings()

        self.db_path = settings["monitoring"]["trade_log_db"]
        self.source = source

        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trade_log (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp  TEXT,
                pair       TEXT,
                direction  TEXT,
                entry_price REAL,
                exit_price REAL,
                pnl        REAL,
                signal     INTEGER,
                prob_up    REAL,
                prob_down  REAL,
                source     TEXT
            )
            """
        )
        conn.commit()
        conn.close()

    def log_trade(
        self,
        pair: str,
        direction: int,
        entry_price: float,
        exit_price: float,
        pnl: float,
        signal: int = 0,
        prob_up: float = 0.0,
        prob_down: float = 0.0,
    ):
        """Write a single trade record to the database."""
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            INSERT INTO trade_log
                (timestamp, pair, direction, entry_price, exit_price,
                 pnl, signal, prob_up, prob_down, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                pair,
                "LONG" if direction == 1 else "SHORT",
                entry_price,
                exit_price,
                pnl,
                signal,
                prob_up,
                prob_down,
                self.source,
            ),
        )
        conn.commit()
        conn.close()

    def flush(self):
        """No-op for SQLite (auto-committed). Provided for interface symmetry."""
        pass
