"""
Delta Exchange India -- Candle Downloader
=========================================
Fetches historical OHLCV candlestick data from Delta Exchange India API.

Endpoints used:
    - GET /v2/history/candles  (historical OHLC)
    - GET /v2/tickers          (current price)
    - GET /v2/products         (product listing)

Usage (standalone):
    python data_pipeline/downloader.py
"""

import pandas as pd
import requests
from datetime import datetime, timedelta
from config import load_settings, load_secrets


# Resolution mapping: settings granularity -> Delta API resolution
RESOLUTION_MAP = {
    "1": "1m",
    "3": "3m",
    "5": "5m",
    "15": "15m",
    "30": "30m",
    "60": "1h",
    "120": "2h",
    "240": "4h",
    "360": "6h",
    "720": "12h",
    "1440": "1d",
    "10080": "1w",
}


def _get_base_url() -> str:
    """Get Delta Exchange India base URL from secrets or default."""
    try:
        secrets = load_secrets()
        return secrets["delta"].get("base_url", "https://api.india.delta.exchange")
    except FileNotFoundError:
        return "https://api.india.delta.exchange"


def _get_headers() -> dict:
    """Get API headers (no auth needed for public endpoints)."""
    return {
        "Accept": "application/json",
        "Content-Type": "application/json",
    }


def fetch_candles(
    symbol: str = None,
    resolution: str = None,
    start: str = None,
    end: str = None,
) -> pd.DataFrame:
    """
    Download historical OHLCV candles from Delta Exchange India.

    Parameters
    ----------
    symbol : str
        Trading symbol, e.g. "BTCUSD". Defaults to config.
    resolution : str
        Candle resolution, e.g. "5m", "15m", "1h". Defaults to config.
    start : str
        Start datetime "YYYY-MM-DD" or epoch. Defaults to 5 days ago.
    end : str
        End datetime "YYYY-MM-DD" or epoch. Defaults to now.

    Returns
    -------
    pd.DataFrame
        Columns: timestamp, open, high, low, close, volume
    """
    settings = load_settings()
    inst = settings["instrument"]

    symbol = symbol or inst["symbol"]
    if resolution is None:
        gran = str(settings["data"]["granularity"])
        resolution = RESOLUTION_MAP.get(gran, f"{gran}m")

    base_url = _get_base_url()

    # Convert dates to epoch timestamps
    if end is None:
        end_ts = int(datetime.now().timestamp())
    else:
        end_ts = int(datetime.strptime(end, "%Y-%m-%d").timestamp())

    if start is None:
        start_ts = end_ts - (5 * 24 * 3600)  # 5 days
    else:
        start_ts = int(datetime.strptime(start, "%Y-%m-%d").timestamp())

    url = f"{base_url}/v2/history/candles"
    params = {
        "resolution": resolution,
        "symbol": symbol,
        "start": start_ts,
        "end": end_ts,
    }

    print(f"Fetching {resolution} candles for {symbol}...")
    print(f"  Range: {datetime.fromtimestamp(start_ts)} -> {datetime.fromtimestamp(end_ts)}")

    try:
        response = requests.get(url, params=params, headers=_get_headers(), timeout=30)
        response.raise_for_status()
        data = response.json()

        if data.get("success") and data.get("result"):
            rows = []
            for candle in data["result"]:
                rows.append({
                    "timestamp": pd.to_datetime(candle["time"], unit="s"),
                    "open": float(candle["open"]),
                    "high": float(candle["high"]),
                    "low": float(candle["low"]),
                    "close": float(candle["close"]),
                    "volume": float(candle.get("volume", 0)),
                })

            df = pd.DataFrame(rows)
            if not df.empty:
                df = df.sort_values("timestamp").reset_index(drop=True)

            print(f"  Downloaded {len(df)} candles.")
            return df
        else:
            print(f"  API returned no data: {data.get('error', 'unknown')}")
            return pd.DataFrame()

    except requests.exceptions.RequestException as e:
        print(f"  API request failed: {e}")
        return pd.DataFrame()


def fetch_candles_bulk(
    symbol: str = None,
    resolution: str = None,
    from_date: str = None,
    to_date: str = None,
) -> pd.DataFrame:
    """
    Download a large date range by making multiple API calls.

    Delta Exchange allows up to 2000 candles per request, so we paginate.

    Parameters
    ----------
    symbol : str
        Trading symbol. Defaults to config.
    resolution : str
        Candle resolution. Defaults to config.
    from_date : str
        Start date "YYYY-MM-DD". Defaults to lookback_days ago.
    to_date : str
        End date "YYYY-MM-DD". Defaults to today.

    Returns
    -------
    pd.DataFrame
    """
    settings = load_settings()
    lookback = settings["data"]["lookback_days"]

    if to_date is None:
        to_date = datetime.now().strftime("%Y-%m-%d")
    if from_date is None:
        from_date = (datetime.now() - timedelta(days=lookback)).strftime("%Y-%m-%d")

    # For 5m candles, ~288 candles/day, chunk by 5 days (1440 candles)
    gran = str(settings["data"]["granularity"])
    minutes = int(gran)
    candles_per_day = (24 * 60) // minutes  # Crypto trades 24/7
    chunk_days = max(1, 1800 // candles_per_day)  # ~1800 candles per chunk

    start = datetime.strptime(from_date, "%Y-%m-%d")
    end = datetime.strptime(to_date, "%Y-%m-%d")

    all_candles = []
    current = start
    consecutive_empty = 0
    max_consecutive_empty = 20  # Stop after 20 consecutive empty chunks

    while current < end:
        chunk_end = min(current + timedelta(days=chunk_days), end)
        f = current.strftime("%Y-%m-%d")
        t = chunk_end.strftime("%Y-%m-%d")

        try:
            df = fetch_candles(symbol=symbol, resolution=resolution, start=f, end=t)
            if not df.empty:
                all_candles.append(df)
                consecutive_empty = 0  # Reset counter
            else:
                consecutive_empty += 1
        except Exception as e:
            print(f"  Warning: failed for {f}->{t}: {e}")
            consecutive_empty += 1

        # Early exit if too many consecutive empty chunks
        if consecutive_empty >= max_consecutive_empty:
            print(f"  Stopping: {consecutive_empty} consecutive empty chunks.")
            print(f"  API likely has no data before this date range.")
            break

        current = chunk_end

    if all_candles:
        result = pd.concat(all_candles, ignore_index=True)
        result = result.drop_duplicates(subset="timestamp").sort_values("timestamp").reset_index(drop=True)
        print(f"Total candles downloaded: {len(result)}")
        return result
    else:
        print("No candles downloaded.")
        return pd.DataFrame()



def fetch_ticker(symbol: str = None) -> dict:
    """
    Fetch current ticker (price, volume, etc.) for a symbol.

    Returns dict with: last_price, mark_price, open, high, low, close, volume
    """
    settings = load_settings()
    symbol = symbol or settings["instrument"]["symbol"]
    base_url = _get_base_url()

    url = f"{base_url}/v2/tickers/{symbol}"

    try:
        response = requests.get(url, headers=_get_headers(), timeout=10)
        response.raise_for_status()
        data = response.json()

        if data.get("success") and data.get("result"):
            ticker = data["result"]
            return {
                "symbol": ticker.get("symbol", symbol),
                "last_price": float(ticker.get("close", 0)),
                "mark_price": float(ticker.get("mark_price", 0)),
                "open": float(ticker.get("open", 0)),
                "high": float(ticker.get("high", 0)),
                "low": float(ticker.get("low", 0)),
                "volume": float(ticker.get("volume", 0)),
                "turnover": float(ticker.get("turnover", 0)),
            }
    except Exception as e:
        print(f"Ticker fetch failed: {e}")

    return {"symbol": symbol, "last_price": 0, "mark_price": 0}


def fetch_products() -> pd.DataFrame:
    """Fetch list of all available products on Delta Exchange India."""
    base_url = _get_base_url()
    url = f"{base_url}/v2/products"

    try:
        response = requests.get(url, headers=_get_headers(), timeout=15)
        response.raise_for_status()
        data = response.json()

        if data.get("success") and data.get("result"):
            products = data["result"]
            rows = []
            for p in products:
                rows.append({
                    "id": p.get("id"),
                    "symbol": p.get("symbol"),
                    "description": p.get("description"),
                    "contract_type": p.get("contract_type"),
                    "state": p.get("state"),
                    "tick_size": p.get("tick_size"),
                })
            return pd.DataFrame(rows)
    except Exception as e:
        print(f"Products fetch failed: {e}")

    return pd.DataFrame()


def fetch_candles_years(
    symbol: str = None,
    resolution: str = None,
    years: int = 10,
    to_date: str = None,
) -> pd.DataFrame:
    """
    Download multiple YEARS of historical data.

    For crypto (24/7 trading), 10 years = ~1,051,200 candles at 5m resolution.
    This function makes many paginated API calls.

    Parameters
    ----------
    symbol : str
        Trading symbol. Defaults to config.
    resolution : str
        Candle resolution. Defaults to config.
    years : int
        Number of years of history to fetch (default=10).
    to_date : str
        End date "YYYY-MM-DD". Defaults to today.

    Returns
    -------
    pd.DataFrame
    """
    settings = load_settings()

    if to_date is None:
        to_date = datetime.now().strftime("%Y-%m-%d")

    end_dt = datetime.strptime(to_date, "%Y-%m-%d")
    from_date = (end_dt - timedelta(days=years * 365)).strftime("%Y-%m-%d")

    print(f"\n{'='*60}")
    print(f"  Fetching {years} years of data for {symbol or settings['instrument']['symbol']}")
    print(f"  Range: {from_date} -> {to_date}")
    print(f"{'='*60}\n")

    return fetch_candles_bulk(
        symbol=symbol,
        resolution=resolution,
        from_date=from_date,
        to_date=to_date,
    )


def fetch_new_candles(
    symbol: str = None,
    resolution: str = None,
    from_date: str = None,
    to_date: str = None,
) -> pd.DataFrame:
    """
    Fetch only NEW candles from a given start date to now.

    Used by the incremental training system to download only
    data that wasn't previously used.

    Parameters
    ----------
    symbol : str
        Trading symbol. Defaults to config.
    resolution : str
        Candle resolution. Defaults to config.
    from_date : str
        Start date "YYYY-MM-DD" (day after last known data).
    to_date : str
        End date "YYYY-MM-DD". Defaults to today.

    Returns
    -------
    pd.DataFrame
    """
    if from_date is None:
        raise ValueError("from_date is required for incremental fetching")

    if to_date is None:
        to_date = datetime.now().strftime("%Y-%m-%d")

    settings = load_settings()
    symbol = symbol or settings["instrument"]["symbol"]

    print(f"\n  Fetching NEW candles for {symbol}")
    print(f"  From: {from_date} -> {to_date}")

    return fetch_candles_bulk(
        symbol=symbol,
        resolution=resolution,
        from_date=from_date,
        to_date=to_date,
    )


# ------------------------------------------------------------------
# Run this file directly to test the download
# ------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Delta Exchange India -- Data Downloader ===\n")

    # Try to fetch real data
    df = fetch_candles()
    if not df.empty:
        print(df.head(10))
        print(f"\nShape: {df.shape}")
        print(f"Date range: {df['timestamp'].min()} -> {df['timestamp'].max()}")
    else:
        print("No data fetched. Check your internet connection.")

    # Fetch current ticker
    print("\n--- Current Ticker ---")
    ticker = fetch_ticker()
    for k, v in ticker.items():
        print(f"  {k}: {v}")
