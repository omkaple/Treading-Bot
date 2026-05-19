"""
Candle Storage (SQLite)
=======================
Save and load candlestick data to/from a local SQLite database.

Why SQLite?
    - Zero setup (built into Python)
    - Single file, easy to back up
    - Fast enough for our data volumes (tens of thousands of rows)
"""

import os
import sqlite3
import pandas as pd
from config import load_settings


def _get_db_path() -> str:
    """Return the database path from settings, creating parent dirs if needed."""
    settings = load_settings()
    db_path = settings["data"]["db_path"]
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    return db_path


def init_db(db_path: str = None):
    """
    Create the candles table if it doesn't exist yet.

    Schema:
        timestamp  TEXT  (ISO 8601)  -- PRIMARY KEY
        open       REAL
        high       REAL
        low        REAL
        close      REAL
        volume     INTEGER
        pair       TEXT
    """
    db_path = db_path or _get_db_path()
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS candles (
            timestamp TEXT,
            open      REAL,
            high      REAL,
            low       REAL,
            close     REAL,
            volume    INTEGER,
            pair      TEXT,
            PRIMARY KEY (timestamp, pair)
        )
        """
    )
    conn.commit()
    conn.close()
    print(f"Database initialised at {db_path}")


def save_candles(df: pd.DataFrame, pair: str = None, db_path: str = None):
    """
    Save a DataFrame of candles to the SQLite database.

    Duplicate (timestamp, pair) rows are silently ignored (INSERT OR IGNORE).

    Parameters
    ----------
    df : pd.DataFrame
        Must have columns: timestamp, open, high, low, close, volume
    pair : str, optional
        Instrument name. Defaults to config value.
    db_path : str, optional
        Path to SQLite file. Defaults to config value.
    """
    settings = load_settings()
    pair = pair or settings["instrument"]["name"]
    db_path = db_path or _get_db_path()

    init_db(db_path)

    # Add pair column
    df = df.copy()
    df["pair"] = pair
    df["timestamp"] = df["timestamp"].astype(str)

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    # Use INSERT OR IGNORE to skip duplicates (pandas to_sql doesn't support this)
    rows = df[["timestamp", "open", "high", "low", "close", "volume", "pair"]].values.tolist()
    cursor.executemany(
        "INSERT OR IGNORE INTO candles (timestamp, open, high, low, close, volume, pair) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    inserted = cursor.rowcount
    conn.close()

    print(f"Saved {len(df)} candles for {pair} to {db_path} ({inserted} new)")



def load_candles(pair: str = None, db_path: str = None) -> pd.DataFrame:
    """
    Load all candles for a given pair from the database.

    Returns a DataFrame sorted by timestamp with a proper datetime column.
    """
    settings = load_settings()
    pair = pair or settings["instrument"]["name"]
    db_path = db_path or _get_db_path()

    if not os.path.exists(db_path):
        print(f"Database not found at {db_path}. Run the download script first.")
        return pd.DataFrame()

    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        "SELECT * FROM candles WHERE pair = ? ORDER BY timestamp",
        conn,
        params=(pair,),
    )
    conn.close()

    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    print(f"Loaded {len(df)} candles for {pair}")
    return df


def get_date_range(pair: str = None, db_path: str = None) -> tuple:
    """
    Get the earliest and latest timestamps for a pair in the database.

    Returns
    -------
    (min_date, max_date) : tuple of str or (None, None) if no data.
    """
    settings = load_settings()
    pair = pair or settings["instrument"]["name"]
    db_path = db_path or _get_db_path()

    if not os.path.exists(db_path):
        return None, None

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT MIN(timestamp), MAX(timestamp) FROM candles WHERE pair = ?",
        (pair,),
    )
    row = cursor.fetchone()
    conn.close()

    if row and row[0]:
        return row[0], row[1]
    return None, None


def load_candles_range(
    pair: str = None,
    start_date: str = None,
    end_date: str = None,
    db_path: str = None,
) -> pd.DataFrame:
    """
    Load candles for a pair within a specific date range.

    Parameters
    ----------
    pair : str
        Instrument name.
    start_date : str
        Start date "YYYY-MM-DD" (inclusive).
    end_date : str
        End date "YYYY-MM-DD" (inclusive).
    db_path : str
        Path to SQLite file.

    Returns
    -------
    pd.DataFrame
    """
    settings = load_settings()
    pair = pair or settings["instrument"]["name"]
    db_path = db_path or _get_db_path()

    if not os.path.exists(db_path):
        print(f"Database not found at {db_path}.")
        return pd.DataFrame()

    conn = sqlite3.connect(db_path)

    query = "SELECT * FROM candles WHERE pair = ?"
    params = [pair]

    if start_date:
        query += " AND timestamp >= ?"
        params.append(start_date)
    if end_date:
        query += " AND timestamp <= ?"
        params.append(end_date + " 23:59:59")

    query += " ORDER BY timestamp"

    df = pd.read_sql_query(query, conn, params=params)
    conn.close()

    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    print(f"Loaded {len(df)} candles for {pair} ({start_date} -> {end_date})")
    return df


def count_candles(pair: str = None, db_path: str = None) -> int:
    """Count total candles stored for a pair."""
    settings = load_settings()
    pair = pair or settings["instrument"]["name"]
    db_path = db_path or _get_db_path()

    if not os.path.exists(db_path):
        return 0

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM candles WHERE pair = ?", (pair,))
    count = cursor.fetchone()[0]
    conn.close()
    return count


# ------------------------------------------------------------------
# Quick test
# ------------------------------------------------------------------
if __name__ == "__main__":
    # Create a tiny sample and save/load it
    sample = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=5, freq="5min"),
            "open": [1.10, 1.11, 1.12, 1.11, 1.10],
            "high": [1.11, 1.12, 1.13, 1.12, 1.11],
            "low": [1.09, 1.10, 1.11, 1.10, 1.09],
            "close": [1.105, 1.115, 1.125, 1.115, 1.105],
            "volume": [100, 150, 200, 120, 90],
        }
    )
    save_candles(sample, pair="EUR_USD")
    loaded = load_candles(pair="EUR_USD")
    print(loaded)
