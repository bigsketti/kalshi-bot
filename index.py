"""Compare CF Benchmarks BRTI with Coinbase during the settlement minute.

KXBTC15M resolves on the simple average of sixty BRTI prints in the minute
before close, rounded to the cent. The models still receive the Coinbase
average from the tape. This watch only records the difference.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import requests

from account import auth_headers, configured
from config import settings
from market import KALSHI_BASE, Tape, parse_time, strike_from_market
from store import Store

VALUES_PATH = "/trade-api/v2/cfbenchmarks/values"
WINDOW_SEC = 60.0
SAMPLE_SEC = 1.0
# Keep asking until just after the close so the last print can arrive.
FOLLOW_SEC = 1.0
# Then wait briefly before summarizing, in case that request is still out.
SETTLE_LAG_SEC = 2.0


@dataclass(frozen=True)
class IndexView:
    brti: float | None
    brti_avg: float | None
    brti_n: int
    brti_age_sec: float | None
    source: str


@dataclass
class _Print:
    stamp_ms: int
    brti: float
    coinbase: float


@dataclass
class _Window:
    ticker: str
    close: datetime
    strike: float
    prints: list[_Print] = field(default_factory=list)
    seen: set[int] = field(default_factory=set)
    summarized: bool = False


class SettlementWatch:
    """One BRTI print per second through each contract's final minute."""

    def __init__(self, coinbase, store: Store):
        self.coinbase = coinbase
        self.store = store
        self.windows: dict[str, _Window] = {}
        self._next = 0.0
        self.disabled = False
        self._reason = ""

    def poll(self, markets: list[dict], tape: Tape) -> None:
        now = datetime.now(timezone.utc)
        self._finish(now, tape)
        live = self._live(markets, now)
        if not live or self.disabled:
            return
        if time.monotonic() < self._next:
            return
        if not configured():
            self.disabled = True
            self._warn(
                "BRTI off (set KALSHI_API_KEY_ID and KALSHI_KEY_PATH). "
                "The model average is still Coinbase spot."
            )
            return
        self._next = time.monotonic() + SAMPLE_SEC
        reading = self._fetch()
        if reading is None:
            return
        brti, stamp_ms = reading
        if stamp_ms <= 0:
            stamp_ms = int(time.time() * 1000)
        spot = self.coinbase.spot()
        if spot is None or spot <= 0:
            return
        for window in live:
            self._record(window, stamp_ms, brti, spot)

    def seconds_until_due(self, markets: list[dict]) -> float | None:
        """Seconds until the next print, or None when no window is open."""
        if self.disabled:
            return None
        if not self._live(markets, datetime.now(timezone.utc)):
            return None
        return max(0.0, self._next - time.monotonic())

    def view(self, ticker: str, close: datetime, now: datetime) -> IndexView | None:
        """Official prints for one contract during its settlement minute.

        None outside that minute. `unavailable` when the feed is off or empty.
        """
        left = (close - now).total_seconds()
        if left > WINDOW_SEC or left < -FOLLOW_SEC:
            return None
        window = self.windows.get(ticker)
        if self.disabled or window is None or not window.prints:
            return IndexView(None, None, 0, None, "unavailable")
        last = window.prints[-1]
        age = max(0.0, now.timestamp() - (last.stamp_ms / 1000.0))
        average = sum(item.brti for item in window.prints) / len(window.prints)
        return IndexView(last.brti, average, len(window.prints), age, "official")

    def _live(self, markets: list[dict], now: datetime) -> list[_Window]:
        live: list[_Window] = []
        for meta in markets:
            ticker = str(meta.get("ticker") or "")
            close = parse_time(meta.get("close_time") or meta.get("expiration_time"))
            if not ticker or close is None:
                continue
            left = (close - now).total_seconds()
            if left < -FOLLOW_SEC or left > WINDOW_SEC:
                continue
            window = self.windows.get(ticker)
            strike = strike_from_market(meta)
            if window is None:
                window = _Window(ticker, close, strike)
                self.windows[ticker] = window
            elif window.strike <= 0 < strike:
                window.strike = strike
            if not window.summarized:
                live.append(window)
        return live

    def _finish(self, now: datetime, tape: Tape) -> None:
        horizon = now.timestamp() - SETTLE_LAG_SEC
        for window in self.windows.values():
            if window.summarized or window.close.timestamp() > horizon:
                continue
            self._summarize(window, tape)

    def _record(self, window: _Window, stamp_ms: int, brti: float, spot: float) -> None:
        end = window.close.timestamp()
        ts = stamp_ms / 1000.0
        if not (end - WINDOW_SEC < ts <= end) or stamp_ms in window.seen:
            return
        window.seen.add(stamp_ms)
        window.prints.append(_Print(stamp_ms, brti, spot))
        gap = spot - brti
        self.store.insert_index_check(_iso(stamp_ms), window.ticker, brti, spot, gap)
        brti_avg = _mean(item.brti for item in window.prints)
        coinbase_avg = _mean(item.coinbase for item in window.prints)
        left = end - ts
        print(
            f"[index] {window.ticker} {left:.0f}s  "
            f"brti {brti:.2f}  coinbase {spot:.2f}  gap {gap:+.2f}  "
            f"window brti {brti_avg:.2f}  coinbase {coinbase_avg:.2f}  "
            f"n={len(window.prints)}",
            flush=True,
        )

    def _summarize(self, window: _Window, tape: Tape) -> None:
        window.summarized = True
        prints = window.prints
        if not prints:
            print(f"[index] {window.ticker} window  no BRTI prints", flush=True)
            return
        brti_avg = _mean(item.brti for item in prints)
        coinbase_avg = _mean(item.coinbase for item in prints)
        gaps = [item.coinbase - item.brti for item in prints]
        gap = _mean(gaps)
        abs_gap = _mean(abs(item) for item in gaps)
        proxy, _count = tape.coinbase_window(window.close, time.time())
        line = (
            f"[index] {window.ticker} window  n={len(prints)}  "
            f"brti {brti_avg:.2f}  coinbase {coinbase_avg:.2f}  "
            f"gap {gap:+.2f}  abs {abs_gap:.2f}"
        )
        if proxy is not None:
            line += f"  model {proxy:.2f}"
        if window.strike > 0:
            line += f"  strike {window.strike:.2f}  {_sides(brti_avg, coinbase_avg, proxy, window.strike)}"
        if len(prints) < 50:
            line += "  partial"
        print(line, flush=True)

    def _fetch(self) -> tuple[float, int] | None:
        try:
            response = requests.get(
                KALSHI_BASE + VALUES_PATH,
                headers=auth_headers("GET", VALUES_PATH),
                params={"id": "BRTI"},
                timeout=settings.http_timeout,
            )
        except requests.RequestException as exc:
            self._warn(f"BRTI request failed: {exc}")
            return None
        except RuntimeError as exc:
            self.disabled = True
            self._warn(f"BRTI off ({exc})")
            return None
        if response.status_code in (401, 403):
            self.disabled = True
            self._warn(f"BRTI off (auth failed {response.status_code})")
            return None
        if response.status_code >= 400:
            self._warn(f"BRTI {response.status_code}")
            return None
        try:
            payload = response.json()
        except ValueError:
            self._warn("BRTI response was not JSON")
            return None
        parsed = parse_brti(payload)
        if parsed is None:
            self._warn(f"BRTI payload had no value ({_shape(payload)})")
            return None
        return parsed

    def _warn(self, message: str) -> None:
        if message == self._reason:
            return
        self._reason = message
        print(f"[index] {message}", flush=True)


def parse_brti(payload) -> tuple[float, int] | None:
    """Latest BRTI value and its source time in milliseconds."""
    node = _unwrap(payload)
    if isinstance(node, dict) and "BRTI" in node and "value" not in node:
        node = node["BRTI"]
    if isinstance(node, list):
        for item in node:
            if not isinstance(item, dict):
                continue
            if item.get("id") not in (None, "", "BRTI"):
                continue
            pair = _pair(item)
            if pair is not None:
                return pair
        return None
    if isinstance(node, dict):
        return _pair(node)
    return None


def _unwrap(payload):
    node = payload
    for _ in range(3):
        if not isinstance(node, dict) or "value" in node:
            break
        if isinstance(node.get("payload"), (dict, list)):
            node = node["payload"]
            continue
        data = node.get("data")
        if isinstance(data, (dict, list)):
            node = data
            continue
        break
    return node


def _pair(node: dict) -> tuple[float, int] | None:
    if node.get("id") not in (None, "", "BRTI"):
        return None
    try:
        value = float(node["value"])
    except (KeyError, TypeError, ValueError):
        return None
    if value <= 0:
        return None
    raw = node.get("time", node.get("timestamp"))
    try:
        stamp = int(raw)
    except (TypeError, ValueError):
        stamp = 0
    if 0 < stamp < 10_000_000_000:
        stamp *= 1000
    return value, stamp


def _sides(
    brti_avg: float,
    coinbase_avg: float,
    proxy: float | None,
    strike: float,
) -> str:
    """Which series would resolve YES. The contract pays YES at or above the strike."""
    text = f"brti {_yes(brti_avg, strike)}  coinbase {_yes(coinbase_avg, strike)}"
    if proxy is not None:
        text += f"  model {_yes(proxy, strike)}"
    return text


def _yes(average: float, strike: float) -> str:
    if round(average, 2) >= round(strike, 2):
        return "YES"
    return "NO"


def _mean(values) -> float:
    total = 0.0
    count = 0
    for value in values:
        total += value
        count += 1
    if count == 0:
        return 0.0
    return total / count


def _iso(stamp_ms: int) -> str:
    moment = datetime.fromtimestamp(stamp_ms / 1000.0, timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _shape(node, depth: int = 0) -> str:
    if depth > 2:
        return "..."
    if isinstance(node, dict):
        parts = []
        for key, value in list(node.items())[:6]:
            if isinstance(value, dict):
                inner = ",".join(list(value)[:4])
                parts.append(f"{key}:{{{inner}}}")
            elif isinstance(value, list):
                parts.append(f"{key}:list[{len(value)}]")
            else:
                parts.append(str(key))
        return " ".join(parts) or "empty"
    if isinstance(node, list):
        return f"list[{len(node)}]"
    return type(node).__name__
