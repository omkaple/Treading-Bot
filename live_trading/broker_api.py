"""
Delta Exchange India — Broker API Client
==========================================
Wrapper around the Delta Exchange REST API for:
    - Placing orders (limit, market, bracket with SL/TP)
    - Querying open positions
    - Querying wallet balances
    - Fetching live candles

Uses the `delta_rest_client` library or direct REST calls.
Docs: https://docs.delta.exchange

SAFETY: Will NOT place real orders unless live_mode is true in config.
"""

import hmac
import hashlib
import json
import time
import requests
from config import load_settings, load_secrets


class DeltaClient:
    """
    Delta Exchange India broker API client.

    Usage:
        client = DeltaClient()
        client.place_order(size=1, side="buy", symbol="BTCUSD")
        client.get_positions()
        client.get_wallet()
    """

    def __init__(self, settings: dict = None, secrets: dict = None):
        if settings is None:
            settings = load_settings()
        if secrets is None:
            secrets = load_secrets()

        self.settings = settings
        delta_cfg = secrets["delta"]

        self.api_key = delta_cfg["api_key"]
        self.api_secret = delta_cfg["api_secret"]
        self.base_url = delta_cfg.get("base_url", "https://api.india.delta.exchange")

        self.symbol = settings["instrument"]["symbol"]
        self.product_id = settings["instrument"].get("product_id")
        self.leverage = settings["live"].get("leverage", 10)
        self.live_mode = settings["live"].get("live_mode", False)

    # ----------------------------------------------------------
    # Auth helpers
    # ----------------------------------------------------------
    def _sign(self, method: str, path: str, body: str = "") -> dict:
        """Generate signed headers for authenticated requests."""
        timestamp = str(int(time.time()))
        signature_data = method + timestamp + path + body

        signature = hmac.new(
            bytes(self.api_secret, "utf-8"),
            bytes(signature_data, "utf-8"),
            hashlib.sha256,
        ).hexdigest()

        return {
            "api-key": self.api_key,
            "signature": signature,
            "timestamp": timestamp,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _get(self, path: str, params: dict = None) -> dict:
        """Authenticated GET request."""
        url = f"{self.base_url}{path}"
        headers = self._sign("GET", path)
        response = requests.get(url, headers=headers, params=params, timeout=15)
        response.raise_for_status()
        return response.json()

    def _post(self, path: str, body: dict = None) -> dict:
        """Authenticated POST request."""
        url = f"{self.base_url}{path}"
        body_str = json.dumps(body) if body else ""
        headers = self._sign("POST", path, body_str)
        response = requests.post(url, headers=headers, data=body_str, timeout=15)
        response.raise_for_status()
        return response.json()

    def _delete(self, path: str, body: dict = None) -> dict:
        """Authenticated DELETE request."""
        url = f"{self.base_url}{path}"
        body_str = json.dumps(body) if body else ""
        headers = self._sign("DELETE", path, body_str)
        response = requests.delete(url, headers=headers, data=body_str, timeout=15)
        response.raise_for_status()
        return response.json()

    # ----------------------------------------------------------
    # Orders
    # ----------------------------------------------------------
    def place_order(
        self,
        size: int,
        side: str,
        symbol: str = None,
        order_type: str = "market_order",
        limit_price: float = None,
        stop_loss: float = None,
        take_profit: float = None,
    ) -> dict:
        """
        Place an order on Delta Exchange.

        Parameters
        ----------
        size : int
            Number of contracts (always positive).
        side : str
            "buy" or "sell".
        symbol : str
            Product symbol (default: config symbol).
        order_type : str
            "market_order" or "limit_order".
        limit_price : float
            Required for limit orders.
        stop_loss : float
            SL price for bracket order.
        take_profit : float
            TP price for bracket order.

        Returns
        -------
        dict : API response.
        """
        symbol = symbol or self.symbol

        if not self.live_mode:
            print(f"[DEMO] Would place {side.upper()} {size} contracts of {symbol}")
            if stop_loss:
                print(f"  SL: {stop_loss}")
            if take_profit:
                print(f"  TP: {take_profit}")
            return {"status": "demo", "side": side, "size": size, "symbol": symbol}

        # Use bracket order if SL/TP specified
        if stop_loss and take_profit:
            return self.place_bracket_order(
                size=size, side=side, symbol=symbol,
                order_type=order_type, limit_price=limit_price,
                stop_loss_price=stop_loss, take_profit_price=take_profit,
            )

        body = {
            "product_id": self._get_product_id(symbol),
            "size": size,
            "side": side,
            "order_type": order_type,
        }

        if order_type == "limit_order" and limit_price is not None:
            body["limit_price"] = str(limit_price)

        print(f"Placing {side.upper()} {order_type}: {size} contracts of {symbol}")

        try:
            result = self._post("/v2/orders", body)
            print(f"  Order response: {result.get('result', {}).get('id', 'N/A')}")
            return result
        except Exception as e:
            print(f"  Order failed: {e}")
            return {"error": str(e)}

    def place_bracket_order(
        self,
        size: int,
        side: str,
        symbol: str = None,
        order_type: str = "market_order",
        limit_price: float = None,
        stop_loss_price: float = None,
        take_profit_price: float = None,
    ) -> dict:
        """
        Place a bracket order with built-in SL and TP.
        """
        symbol = symbol or self.symbol

        body = {
            "product_id": self._get_product_id(symbol),
            "size": size,
            "side": side,
            "order_type": order_type,
            "bracket_stop_loss_price": str(stop_loss_price),
            "bracket_take_profit_price": str(take_profit_price),
            "bracket_stop_loss_limit_price": str(stop_loss_price),
            "bracket_take_profit_limit_price": str(take_profit_price),
        }

        if order_type == "limit_order" and limit_price is not None:
            body["limit_price"] = str(limit_price)

        print(f"Placing BRACKET {side.upper()}: {size} contracts of {symbol}")
        print(f"  SL: {stop_loss_price} | TP: {take_profit_price}")

        try:
            result = self._post("/v2/orders/bracket", body)
            print(f"  Bracket order ID: {result.get('result', {}).get('id', 'N/A')}")
            return result
        except Exception as e:
            print(f"  Bracket order failed: {e}")
            return {"error": str(e)}

    def cancel_order(self, order_id: int) -> dict:
        """Cancel an order by ID."""
        body = {"id": order_id, "product_id": self._get_product_id()}
        return self._delete("/v2/orders", body)

    def cancel_all_orders(self, symbol: str = None) -> dict:
        """Cancel all open orders for a symbol."""
        symbol = symbol or self.symbol
        body = {
            "product_id": self._get_product_id(symbol),
            "cancel_limit_orders": True,
            "cancel_stop_orders": True,
        }
        return self._delete("/v2/orders/all", body)

    def get_active_orders(self, symbol: str = None) -> list:
        """Get all active (open) orders."""
        result = self._get("/v2/orders")
        if result.get("success"):
            orders = result.get("result", [])
            if symbol:
                orders = [o for o in orders if o.get("product_symbol") == symbol]
            return orders
        return []

    # ----------------------------------------------------------
    # Positions
    # ----------------------------------------------------------
    def get_positions(self, symbol: str = None) -> list:
        """Get all open positions."""
        try:
            result = self._get("/v2/positions/margined")
            if result.get("success"):
                positions = result.get("result", [])
                if symbol:
                    positions = [
                        p for p in positions
                        if p.get("product_symbol") == symbol and p.get("size", 0) != 0
                    ]
                return positions
        except Exception as e:
            print(f"Positions fetch failed: {e}")
        return []

    def close_position(self, symbol: str = None) -> dict:
        """Close an open position by placing an opposing market order."""
        symbol = symbol or self.symbol
        positions = self.get_positions(symbol)
        results = []

        for pos in positions:
            size = int(pos.get("size", 0))
            if size > 0:
                # Long position -> sell to close
                r = self.place_order(size=abs(size), side="sell", symbol=symbol)
                results.append(r)
            elif size < 0:
                # Short position -> buy to close
                r = self.place_order(size=abs(size), side="buy", symbol=symbol)
                results.append(r)

        print(f"Closed {len(results)} position(s) for {symbol}")
        return results

    # ----------------------------------------------------------
    # Wallet / Account
    # ----------------------------------------------------------
    def get_wallet(self) -> dict:
        """Get wallet balances."""
        try:
            result = self._get("/v2/wallet/balances")
            if result.get("success"):
                balances = result.get("result", [])
                # Find INR balance
                for b in balances:
                    if b.get("asset_symbol") == "INR":
                        return {
                            "asset": "INR",
                            "balance": float(b.get("balance", 0)),
                            "available": float(b.get("available_balance", 0)),
                            "blocked_margin": float(b.get("blocked_margin", 0)),
                        }
                # Return first balance if INR not found
                if balances:
                    b = balances[0]
                    return {
                        "asset": b.get("asset_symbol", "UNKNOWN"),
                        "balance": float(b.get("balance", 0)),
                        "available": float(b.get("available_balance", 0)),
                        "blocked_margin": float(b.get("blocked_margin", 0)),
                    }
        except Exception as e:
            print(f"Wallet fetch failed: {e}")

        return {"asset": "INR", "balance": 0, "available": 0, "blocked_margin": 0}

    # ----------------------------------------------------------
    # Helpers
    # ----------------------------------------------------------
    def _get_product_id(self, symbol: str = None) -> int:
        """Get product ID for a symbol."""
        if symbol is None or symbol == self.symbol:
            return self.product_id

        # Lookup from presets
        from config.instruments import get_preset
        try:
            preset = get_preset(symbol)
            return preset["product_id"]
        except ValueError:
            return self.product_id

    def set_leverage(self, leverage: int, symbol: str = None) -> dict:
        """Set leverage for a product."""
        product_id = self._get_product_id(symbol)
        body = {
            "product_id": product_id,
            "leverage": str(leverage),
        }
        try:
            return self._post("/v2/orders/leverage", body)
        except Exception as e:
            print(f"Set leverage failed: {e}")
            return {"error": str(e)}
