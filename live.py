"""Kalshi IOC orders. The paper loop calls maybe_send, which returns immediately
unless the environment and a promotion row both allow that model.
"""

from __future__ import annotations

import os
import uuid

import requests

from account import auth_headers
from config import settings
from store import Store

ORDER_PATH = "/trade-api/v2/portfolio/orders"
ORDER_URL = "https://api.elections.kalshi.com" + ORDER_PATH
TIMEOUT = settings.live_timeout


def live_allowed(store: Store, model: str) -> bool:
    """True only when the env flags and a promotions row all name this model."""
    if os.environ.get("KALSHI_LIVE") != "1":
        return False
    enabled = {
        name.strip().upper()
        for name in os.environ.get("KALSHI_LIVE_MODELS", "").split(",")
        if name.strip()
    }
    if model.upper() not in enabled:
        return False
    return store.is_promoted(model)


def maybe_send(
    store: Store,
    model: str,
    ticker: str,
    action: str,
    side: str,
    count: int,
    price_cents: int,
) -> None:
    """Submit one IOC limit when live_allowed. Otherwise do nothing."""
    if not live_allowed(store, model):
        return
    try:
        status = submit_order(ticker, action, side, count, price_cents)
    except Exception as exc:
        print(f"[live] {model} {action} {side} {ticker} failed: {exc}", flush=True)
        return
    print(
        f"[live] {model} {action} {side} {ticker} x{count} @{price_cents}c {status}",
        flush=True,
    )


def submit_order(
    ticker: str,
    action: str,
    side: str,
    count: int,
    price_cents: int,
) -> str:
    """POST one immediate-or-cancel limit. Returns the Kalshi order status."""
    side_name = side.lower()
    body = {
        "ticker": ticker,
        "action": action,
        "side": side_name,
        "count": int(count),
        "type": "limit",
        "time_in_force": "immediate_or_cancel",
        "client_order_id": str(uuid.uuid4()),
    }
    price_key = "yes_price" if side_name == "yes" else "no_price"
    body[price_key] = int(price_cents)
    response = requests.post(
        ORDER_URL,
        headers=auth_headers("POST", ORDER_PATH),
        json=body,
        timeout=TIMEOUT,
    )
    if response.status_code in (401, 403):
        raise RuntimeError(f"auth failed ({response.status_code})")
    response.raise_for_status()
    payload = response.json()
    order = payload.get("order", payload) if isinstance(payload, dict) else {}
    return str(order.get("status") or "submitted")
