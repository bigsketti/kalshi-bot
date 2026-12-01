"""Public Kalshi and Coinbase feeds.

No API key. Kalshi supplies the KXBTC15M book. Coinbase supplies spot,
recent taker flow, and the top of book.
"""

from __future__ import annotations

import math
import re
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone

import requests

from config import settings

KALSHI_BASE = "https://api.elections.kalshi.com/trade-api/v2"
COINBASE_SPOT = "https://api.coinbase.com/v2/prices/BTC-USD/spot"
COINBASE_TRADES = "https://api.exchange.coinbase.com/products/BTC-USD/trades"
COINBASE_BOOK = "https://api.exchange.coinbase.com/products/BTC-USD/book"

TICK_WINDOW_SEC = settings.tick_window_sec
HTTP_TIMEOUT = settings.http_timeout
STALE_SPOT_SEC = settings.stale_spot_sec
MIN_REALIZED_INTERVALS = 4
MAX_GAP_FRACTION = 0.5

_STRIKE_RE = re.compile(r"-[BC](\d+)(?:T\d+)?$")


@dataclass
class Contract:
    ticker: str
    strike: float
    close_time: datetime
    minutes_left: float
    yes_bid: int
    yes_ask: int
    no_bid: int
    no_ask: int
    outcome: int | None


@dataclass
class TapeFeatures:
    spot: float
    age_sec: float
    rv_1: float | None
    rv_5: float | None
    rv_15: float | None
    rv_n_1: int
    rv_n_5: int
    rv_n_15: int
    vol_accel: float | None
    r1: float
    r5: float
    signed_flow: float
    imbalance: float
    coinbase_avg: float | None
    coinbase_n: int
    mean_5: float | None


def _session() -> requests.Session:
    session = requests.Session()
    session.headers["Accept"] = "application/json"
    session.headers["User-Agent"] = "kalshi-bot/0.1"
    return session


def cents_from_dollars(value) -> int | None:
    try:
        return int(round(float(value) * 100))
    except (TypeError, ValueError):
        return None


def price_cents(payload: dict, name: str) -> int:
    """Read a Kalshi price. Dollar fields win when they are present."""
    dollars = payload.get(f"{name}_dollars")
    if dollars not in (None, ""):
        parsed = cents_from_dollars(dollars)
        if parsed is not None:
            return parsed
    legacy = payload.get(name)
    if legacy in (None, ""):
        return 0
    try:
        return int(round(float(legacy)))
    except (TypeError, ValueError):
        return 0


def _level_cents(price, dollars: bool) -> int | None:
    if dollars or (isinstance(price, str) and "." in price):
        return cents_from_dollars(price)
    if isinstance(price, float) and 0 < price <= 1:
        return cents_from_dollars(price)
    try:
        return int(round(float(price)))
    except (TypeError, ValueError):
        return None


def best_bid_cents(orderbook: dict, side: str) -> int:
    """Highest bid on one side of a Kalshi book. 0 when the side is empty."""
    books = []
    for key in ("orderbook", "orderbook_fp"):
        nested = orderbook.get(key)
        if isinstance(nested, dict):
            books.append(nested)
    if isinstance(orderbook, dict):
        books.append(orderbook)

    best = 0
    for book in books:
        for name in (side, f"{side}_dollars"):
            raw = book.get(name)
            if not raw:
                continue
            dollars = name.endswith("_dollars")
            pairs = raw.items() if isinstance(raw, dict) else raw
            for item in pairs:
                if isinstance(item, dict):
                    price = item.get("price")
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    price = item[0]
                else:
                    continue
                cents = _level_cents(price, dollars)
                if cents is not None and cents > best:
                    best = cents
    return best


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def parse_outcome(value) -> int | None:
    if value is True or value == 1:
        return 1
    if value is False or value == 0:
        return 0
    if value is None or value == "":
        return None
    text = str(value).strip().lower()
    if text in ("yes", "1", "true"):
        return 1
    if text in ("no", "0", "false"):
        return 0
    return None


def outcome_from_market(market: dict) -> int | None:
    for field in ("result", "finalized_outcome", "final_result"):
        parsed = parse_outcome(market.get(field))
        if parsed is not None:
            return parsed
    return None


def strike_from_market(market: dict) -> float:
    for key in ("floor_strike", "cap_strike", "result_value", "strike_price"):
        raw = market.get(key)
        if raw in (None, "", 0):
            continue
        try:
            strike = float(raw)
        except (TypeError, ValueError):
            continue
        if strike > 0:
            return strike
    match = _STRIKE_RE.search(str(market.get("ticker", "")))
    if match:
        return float(match.group(1))
    return 0.0


def quotes_from(market: dict, orderbook: dict) -> tuple[int, int, int, int]:
    """YES/NO bids and asks in cents. Asks fall back to the complementary bid."""
    yes_bid = price_cents(market, "yes_bid")
    yes_ask = price_cents(market, "yes_ask")
    no_bid = price_cents(market, "no_bid")
    no_ask = price_cents(market, "no_ask")

    if yes_bid <= 0:
        yes_bid = best_bid_cents(orderbook, "yes")
    if no_bid <= 0:
        no_bid = best_bid_cents(orderbook, "no")
    if yes_ask <= 0 and no_bid > 0:
        yes_ask = 100 - no_bid
    if no_ask <= 0 and yes_bid > 0:
        no_ask = 100 - yes_bid
    return yes_bid, yes_ask, no_bid, no_ask


class Kalshi:
    def __init__(self):
        self.session = _session()

    def _get(self, path: str, params: dict | None = None) -> dict:
        response = self.session.get(
            KALSHI_BASE + path, params=params, timeout=HTTP_TIMEOUT
        )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            return {}
        return data

    def discover(self) -> list[dict]:
        data = self._get(
            "/markets",
            {"series_ticker": "KXBTC15M", "status": "open", "limit": 100},
        )
        return list(data.get("markets") or [])

    def market(self, ticker: str) -> dict:
        data = self._get(f"/markets/{ticker}")
        market = data.get("market", data)
        return market if isinstance(market, dict) else {}

    def orderbook(self, ticker: str) -> dict:
        return self._get(f"/markets/{ticker}/orderbook")

    def contract(self, meta: dict, now: datetime | None = None) -> Contract | None:
        ticker = str(meta.get("ticker") or "")
        if not ticker:
            return None
        try:
            market = self.market(ticker)
        except requests.RequestException as exc:
            print(f"[kalshi] {ticker} market failed: {exc}", flush=True)
            return None
        try:
            book = self.orderbook(ticker)
        except requests.RequestException as exc:
            print(f"[kalshi] {ticker} book failed: {exc}", flush=True)
            book = {}
        return contract_from(market or meta, book, now)

    def outcome(self, ticker: str) -> int | None:
        try:
            market = self.market(ticker)
        except requests.RequestException as exc:
            print(f"[kalshi] {ticker} outcome failed: {exc}", flush=True)
            return None
        return outcome_from_market(market)


def contract_from(market: dict, orderbook: dict, now: datetime | None = None) -> Contract | None:
    ticker = str(market.get("ticker") or "")
    strike = strike_from_market(market)
    close_time = parse_time(market.get("close_time") or market.get("expiration_time"))
    if not ticker or strike <= 0 or close_time is None:
        return None
    now = now or datetime.now(timezone.utc)
    minutes_left = (close_time - now).total_seconds() / 60.0
    yes_bid, yes_ask, no_bid, no_ask = quotes_from(market, orderbook)
    return Contract(
        ticker=ticker,
        strike=strike,
        close_time=close_time,
        minutes_left=minutes_left,
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        no_bid=no_bid,
        no_ask=no_ask,
        outcome=outcome_from_market(market),
    )


class Coinbase:
    def __init__(self):
        self.session = _session()

    def _get(self, url: str, params: dict | None = None):
        response = self.session.get(url, params=params, timeout=HTTP_TIMEOUT)
        response.raise_for_status()
        return response.json()

    def spot(self) -> float | None:
        try:
            payload = self._get(COINBASE_SPOT)
            return float(payload["data"]["amount"])
        except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
            print(f"[coinbase] spot failed: {exc}", flush=True)
            return None

    def trades(self) -> list[dict]:
        try:
            payload = self._get(COINBASE_TRADES, {"limit": 100})
        except requests.RequestException as exc:
            print(f"[coinbase] trades failed: {exc}", flush=True)
            return []
        return payload if isinstance(payload, list) else []

    def book(self) -> tuple[float, float]:
        """Best bid size and best ask size. (0, 0) on failure."""
        try:
            payload = self._get(COINBASE_BOOK, {"level": 1})
            bid_size = float(payload["bids"][0][1])
            ask_size = float(payload["asks"][0][1])
            return bid_size, ask_size
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as exc:
            print(f"[coinbase] book failed: {exc}", flush=True)
            return 0.0, 0.0


@dataclass(frozen=True)
class RealizedVol:
    rate: float | None
    count: int


class Tape:
    """Spot history, taker flow, and top-of-book imbalance."""

    def __init__(self):
        self.ticks: deque[tuple[float, float]] = deque()
        self.spot: float | None = None
        self.updated_at: float = 0.0
        self.signed_flow: float = 0.0
        self.imbalance: float = 0.0

    def update(self, coinbase: Coinbase, now: float | None = None) -> None:
        now = time.time() if now is None else now
        price = coinbase.spot()
        if price is not None and price > 0:
            self.spot = price
            self.updated_at = now
            self.ticks.append((now, price))
            self._trim(now)
        self.signed_flow = _signed_flow(coinbase.trades())
        self.imbalance = _imbalance(*coinbase.book())

    def features(self, close_time: datetime, now: float | None = None) -> TapeFeatures | None:
        if self.spot is None:
            return None
        now = time.time() if now is None else now
        r1 = self._return(now, 60)
        r5 = self._return(now, 300)
        rv_1 = self.realized(now, 60)
        rv_5 = self.realized(now, 300)
        rv_15 = self.realized(now, 900)
        coinbase_avg, coinbase_n = self.coinbase_window(close_time, now)
        return TapeFeatures(
            spot=self.spot,
            age_sec=max(0.0, now - self.updated_at),
            rv_1=rv_1.rate,
            rv_5=rv_5.rate,
            rv_15=rv_15.rate,
            rv_n_1=rv_1.count,
            rv_n_5=rv_5.count,
            rv_n_15=rv_15.count,
            vol_accel=_vol_accel(rv_1.rate, rv_5.rate),
            r1=r1,
            r5=r5,
            signed_flow=self.signed_flow,
            imbalance=self.imbalance,
            coinbase_avg=coinbase_avg,
            coinbase_n=coinbase_n,
            mean_5=self.mean_5(now),
        )

    def mean_5(self, now: float) -> float | None:
        """Average tick over the last 5 minutes. None until the tape spans that long."""
        if not self.ticks:
            return None
        if now - self.ticks[0][0] < 300:
            return None
        start = now - 300
        prices = [price for ts, price in self.ticks if ts >= start]
        if not prices:
            return None
        return sum(prices) / len(prices)

    def realized(self, now: float, window_sec: float) -> RealizedVol:
        """Dollars per square-root minute, and how many intervals that used.

        The rate is withheld when the tape does not span the window, one gap
        is most of the window, fewer than four intervals are present, or the
        latest spot is older than the stale limit. A fresh tape closes the
        open gap from the last tick to now at zero price change.
        """
        empty = RealizedVol(None, 0)
        if len(self.ticks) < 2:
            return empty
        if now - self.ticks[0][0] < window_sec:
            return empty
        age = now - self.updated_at if self.updated_at else window_sec
        fresh = age <= STALE_SPOT_SEC
        start = now - window_sec
        sum_sq = 0.0
        elapsed_min = 0.0
        count = 0
        widest = 0.0
        previous_ts, previous_price = self.ticks[0]
        for ts, price in self.ticks:
            if ts <= start:
                previous_ts, previous_price = ts, price
                continue
            if previous_ts >= now:
                break
            dt_sec = ts - previous_ts
            if dt_sec > 0:
                sum_sq += (price - previous_price) ** 2
                elapsed_min += dt_sec / 60.0
                count += 1
                widest = max(widest, dt_sec)
            previous_ts, previous_price = ts, price
        if fresh and previous_ts < now:
            dt_sec = now - previous_ts
            if dt_sec > 0:
                elapsed_min += dt_sec / 60.0
                count += 1
                widest = max(widest, dt_sec)
        if (
            not fresh
            or count < MIN_REALIZED_INTERVALS
            or widest > MAX_GAP_FRACTION * window_sec
            or elapsed_min <= 0
        ):
            return RealizedVol(None, count)
        return RealizedVol(math.sqrt(sum_sq / elapsed_min), count)

    def coinbase_window(self, close_time: datetime, now: float) -> tuple[float | None, int]:
        """Mean Coinbase spot on (close-60s, close], and how many ticks that used.

        The opening boundary is excluded, matching the official 60-print window.
        This is not CF Benchmarks BRTI. None before the window opens.
        """
        end = close_time.timestamp()
        start = end - 60.0
        if now < start:
            return None, 0
        prices = [price for ts, price in self.ticks if start < ts <= min(now, end)]
        if not prices:
            return None, 0
        return sum(prices) / len(prices), len(prices)

    def _return(self, now: float, seconds: int) -> float:
        target = now - seconds
        past = None
        for ts, price in self.ticks:
            if ts <= target:
                past = price
            else:
                break
        if past is None or self.spot is None:
            return 0.0
        return self.spot - past

    def _trim(self, now: float) -> None:
        tick_cutoff = now - TICK_WINDOW_SEC
        while self.ticks and self.ticks[0][0] < tick_cutoff:
            self.ticks.popleft()


def _signed_flow(trades: list[dict]) -> float:
    """Taker buy minus taker sell, scaled to [-1, 1].

    Coinbase labels the maker side. A maker sell is a taker buy.
    """
    taker_buy = 0.0
    taker_sell = 0.0
    for trade in trades:
        try:
            size = float(trade.get("size") or 0)
        except (TypeError, ValueError):
            continue
        side = str(trade.get("side") or "").lower()
        if side == "sell":
            taker_buy += size
        elif side == "buy":
            taker_sell += size
    total = taker_buy + taker_sell
    if total <= 0:
        return 0.0
    return (taker_buy - taker_sell) / total


def _imbalance(bid_size: float, ask_size: float) -> float:
    total = bid_size + ask_size
    if total <= 0:
        return 0.0
    return (bid_size - ask_size) / total


def _vol_accel(rv_1: float | None, rv_5: float | None) -> float | None:
    """Last minute divided by the last five minutes. None when that ratio is undefined."""
    if rv_1 is None or rv_5 is None or rv_5 <= 0:
        return None
    return rv_1 / rv_5
