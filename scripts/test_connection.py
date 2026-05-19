"""
Delta Exchange India — Connection Test
=======================================
Tests API connectivity, fetches live data, and checks auth.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("=" * 55)
print("  DELTA EXCHANGE INDIA — CONNECTION TEST")
print("=" * 55)

# 1. Test config loading
from config import load_settings, load_secrets
settings = load_settings()
secrets = load_secrets()
print("[OK] Config loaded")
print(f"  Instrument: {settings['instrument']['name']}")
print(f"  Base URL:   {secrets['delta']['base_url']}")
print(f"  API Key:    {secrets['delta']['api_key'][:10]}...")
print(f"  Equity:     Rs {settings['risk']['initial_equity']}")
print(f"  Leverage:   {settings['live']['leverage']}x")
print(f"  Live Mode:  {settings['live']['live_mode']}")
print()

# 2. Test fetching live ticker
print("--- Fetching BTCUSD Ticker ---")
from data_pipeline.downloader import fetch_ticker
ticker = fetch_ticker("BTCUSD")
print(f"  Symbol:     {ticker.get('symbol')}")
print(f"  Last Price: ${ticker.get('last_price'):,.2f}")
print(f"  Mark Price: ${ticker.get('mark_price'):,.2f}")
print(f"  Volume:     {ticker.get('volume'):,.0f}")
print()

# 3. Test fetching candles
print("--- Fetching Recent 5m Candles ---")
from data_pipeline.downloader import fetch_candles
df = fetch_candles(symbol="BTCUSD", resolution="5m")
if not df.empty:
    print(f"  Candles:    {len(df)} bars")
    print(f"  From:       {df['timestamp'].min()}")
    print(f"  To:         {df['timestamp'].max()}")
    print(f"  Last Close: ${df['close'].iloc[-1]:,.2f}")
    print(f"  Last Vol:   {df['volume'].iloc[-1]:,.0f}")
else:
    print("  No candles returned. API may be down or symbol not available.")
print()

# 4. Test broker client (auth check)
print("--- Testing Authenticated API (Wallet/Positions) ---")
from live_trading.broker_api import DeltaClient
client = DeltaClient()
wallet = client.get_wallet()
print(f"  Asset:          {wallet.get('asset', 'N/A')}")
print(f"  Balance:        Rs {wallet.get('balance', 0):,.2f}")
print(f"  Available:      Rs {wallet.get('available', 0):,.2f}")
print(f"  Blocked Margin: Rs {wallet.get('blocked_margin', 0):,.2f}")

positions = client.get_positions("BTCUSD")
print(f"  Open Positions: {len(positions)}")
print()

print("=" * 55)
print("  CONNECTION TEST COMPLETE!")
print("=" * 55)
