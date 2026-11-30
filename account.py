"""Read-only Kalshi account view.

Signs with KALSHI_API_KEY_ID and KALSHI_KEY_PATH. Missing credentials skip
the read. This module does not place orders.
"""

from __future__ import annotations

import base64
import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests

from config import settings

BALANCE_PATH = "/trade-api/v2/portfolio/balance"
POSITIONS_PATH = "/trade-api/v2/portfolio/positions"
TIMEOUT = settings.http_timeout

_private_key = None
_key_error: str | None = None


@dataclass(frozen=True)
class Position:
    ticker: str
    side: str
    qty: int


@dataclass(frozen=True)
class AccountView:
    balance_cents: int | None
    positions: tuple[Position, ...]
    error: str | None


def configured() -> bool:
    return bool(os.environ.get("KALSHI_API_KEY_ID") and os.environ.get("KALSHI_KEY_PATH"))


def auth_headers(method: str, path: str) -> dict:
    """RSA-PSS headers for one Kalshi request. `path` has no query string."""
    key_id = os.environ.get("KALSHI_API_KEY_ID", "")
    if not key_id:
        raise RuntimeError("KALSHI_API_KEY_ID is unset")
    timestamp_ms = str(int(time.time() * 1000))
    signature = _sign(timestamp_ms + method.upper() + path)
    return {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "KALSHI-ACCESS-KEY": key_id,
        "KALSHI-ACCESS-TIMESTAMP": timestamp_ms,
        "KALSHI-ACCESS-SIGNATURE": signature,
    }


def fetch_account() -> AccountView:
    """Balance and open positions. Error text is set when the read cannot finish."""
    if not configured():
        return AccountView(None, (), "skipped")
    try:
        balance = _get(BALANCE_PATH)
        positions = _get(POSITIONS_PATH, {"limit": 200})
    except Exception as exc:
        return AccountView(None, (), str(exc))
    return AccountView(_balance_cents(balance), _positions(positions), None)


def format_account(view: AccountView) -> str:
    if view.error == "skipped":
        return "[account] skipped (set KALSHI_API_KEY_ID and KALSHI_KEY_PATH)"
    if view.error:
        return f"[account] read failed: {view.error}"
    balance = "unknown" if view.balance_cents is None else f"${view.balance_cents / 100:.2f}"
    if not view.positions:
        return f"[account] balance {balance}  positions 0"
    held = " ".join(f"{item.ticker}:{item.side} x{item.qty}" for item in view.positions)
    return f"[account] balance {balance}  positions {len(view.positions)}  {held}"


def print_account() -> None:
    view = fetch_account()
    from state import set_account
    set_account(view)
    print(format_account(view), flush=True)


def _sign(text: str) -> str:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding

    key = _load_key()
    signature = key.sign(
        text.encode("utf-8"),
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.DIGEST_LENGTH,
        ),
        hashes.SHA256(),
    )
    return base64.b64encode(signature).decode("utf-8")


def _load_key():
    global _private_key, _key_error
    if _private_key is not None:
        return _private_key
    if _key_error is not None:
        raise RuntimeError(_key_error)
    path = Path(os.environ.get("KALSHI_KEY_PATH", ""))
    if not path.is_file():
        _key_error = f"key file not found: {path}"
        raise RuntimeError(_key_error)
    try:
        from cryptography.hazmat.primitives import serialization

        _private_key = serialization.load_pem_private_key(path.read_bytes(), password=None)
    except Exception as exc:
        _key_error = f"key load failed: {type(exc).__name__}"
        raise RuntimeError(_key_error) from exc
    return _private_key


def _get(path: str, params: dict | None = None) -> dict:
    response = requests.get(
        "https://api.elections.kalshi.com" + path,
        headers=auth_headers("GET", path),
        params=params,
        timeout=TIMEOUT,
    )
    if response.status_code in (401, 403):
        raise RuntimeError(f"auth failed ({response.status_code})")
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        return {}
    return payload


def _balance_cents(payload: dict) -> int | None:
    if payload.get("balance") is not None:
        try:
            return int(payload["balance"])
        except (TypeError, ValueError):
            return None
    dollars = payload.get("balance_dollars")
    if dollars in (None, ""):
        return None
    try:
        return int(round(float(dollars) * 100))
    except (TypeError, ValueError):
        return None


def _positions(payload: dict) -> tuple[Position, ...]:
    raw = payload.get("market_positions", payload.get("positions", []))
    if not isinstance(raw, list):
        return ()
    held: list[Position] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        qty = _qty(item)
        if qty == 0:
            continue
        ticker = str(item.get("ticker") or item.get("market_ticker") or "")
        if not ticker:
            continue
        held.append(Position(ticker, "YES" if qty > 0 else "NO", abs(qty)))
    return tuple(held)


def _qty(item: dict) -> int:
    for key in ("position", "position_fp", "quantity"):
        raw = item.get(key)
        if raw in (None, ""):
            continue
        try:
            return int(round(float(raw)))
        except (TypeError, ValueError):
            continue
    return 0
