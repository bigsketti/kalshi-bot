"""Paper loop for the KXBTC15M models.

Run from this directory:

    python bot.py
    python score.py
    python backtest.py

The status page is printed when the loop starts.

A, B, C, D, and E are scored together. B through E paper-trade.
Live orders stay off until the status page arms a model that promote.py
has already accepted.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import requests

from account import print_account
from config import settings
from index import SettlementWatch
from market import Coinbase, Kalshi, Tape
from paper import Paper
from store import Store
from web import start_page

POLL_SEC = settings.poll_sec
DISCOVER_SEC = settings.discover_sec
ACCOUNT_SEC = settings.account_sec
SETTLE_LOOKBACK = timedelta(hours=settings.settle_lookback_hours)


def main() -> None:
    store = Store()
    kalshi = Kalshi()
    coinbase = Coinbase()
    tape = Tape()
    paper = Paper(store)
    watch = SettlementWatch(coinbase, store)
    open_markets: list[dict] = []
    next_discover = 0.0
    next_account = 0.0
    next_poll = 0.0
    print(
        "[bot] paper books A (flat), B (vol), C (momentum), D (reversion), E (combined)",
        flush=True,
    )
    if store.live_enabled():
        armed = ", ".join(sorted(store.live_model_names())) or "no books"
        print(f"[bot] live orders on for {armed}", flush=True)
    else:
        print("[bot] live orders off. Arm a promoted book on the status page.", flush=True)
    start_page()
    try:
        while True:
            now = time.monotonic()
            if now >= next_poll:
                tape.update(coinbase)
                if now >= next_account:
                    print_account()
                    next_account = now + ACCOUNT_SEC
                if now >= next_discover:
                    found = _discover(kalshi)
                    if found is not None:
                        open_markets = found
                    next_discover = now + DISCOVER_SEC
                seen = _scan(kalshi, tape, paper, open_markets, watch)
                _settle_finished(kalshi, paper, store, seen)
                next_poll = now + POLL_SEC
            watch.poll(open_markets, tape)
            delay = next_poll - time.monotonic()
            sooner = watch.seconds_until_due(open_markets)
            if sooner is not None:
                delay = min(delay, sooner)
            time.sleep(max(0.0, delay))
    except KeyboardInterrupt:
        print("[bot] stopped", flush=True)
    finally:
        store.close()


def _discover(kalshi: Kalshi) -> list[dict] | None:
    try:
        markets = kalshi.discover()
    except requests.RequestException as exc:
        print(f"[kalshi] discover failed: {exc}", flush=True)
        return None
    print(f"[discover] {len(markets)} open KXBTC15M", flush=True)
    return markets


def _scan(kalshi: Kalshi, tape: Tape, paper: Paper, markets: list[dict], watch) -> set[str]:
    seen: set[str] = set()
    if tape.spot is None:
        print("[coinbase] waiting for a spot price", flush=True)
        return seen
    now = datetime.now(timezone.utc)
    for meta in markets:
        contract = kalshi.contract(meta, now)
        if contract is None:
            continue
        seen.add(contract.ticker)
        features = tape.features(contract.close_time)
        if features is None:
            continue
        paper.on_contract(
            contract,
            features,
            watch.view(contract.ticker, contract.close_time, now),
        )
    return seen


def _settle_finished(kalshi: Kalshi, paper: Paper, store: Store, still_open: set[str]) -> None:
    cutoff = (datetime.now(timezone.utc) - SETTLE_LOOKBACK).strftime("%Y-%m-%dT%H:%M:%SZ")
    for ticker in store.unsettled_tickers(cutoff):
        if ticker in still_open:
            continue
        outcome = kalshi.outcome(ticker)
        if outcome is None:
            continue
        paper.settle(ticker, outcome)


if __name__ == "__main__":
    main()
