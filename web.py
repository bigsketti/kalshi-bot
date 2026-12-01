"""Local status page. Listens on 127.0.0.1 only."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from backtest import brier_by_market, brier_market_band
from config import settings
from inputs import skill_report
from models import (
    PROB_COLUMN,
    STARTING_BANKROLL_CENTS,
    TRADE_MODELS,
    choose_entry,
    exit_cushion_cents,
    min_edge_cents,
    should_exit,
)
from state import get_account
from store import Store, hold_seconds

INDEX = Path(__file__).resolve().parent / "static" / "index.html"
HOST = "127.0.0.1"
LABELS = {
    "B": "volatility",
    "C": "momentum",
    "D": "reversion",
    "E": "combined",
}


def start_page() -> None:
    try:
        server = ThreadingHTTPServer((HOST, settings.page_port), Handler)
    except OSError as exc:
        print(f"[page] not started: {exc}", flush=True)
        return
    thread = threading.Thread(target=server.serve_forever, name="status-page", daemon=True)
    thread.start()
    print(f"[page] http://{HOST}:{settings.page_port}", flush=True)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/state":
            self._json(build_state())
            return
        if path in ("/", "/index.html"):
            self._bytes(INDEX.read_bytes(), "text/html; charset=utf-8")
            return
        self.send_error(404)

    def log_message(self, fmt: str, *args) -> None:
        return

    def _json(self, payload: dict) -> None:
        self._bytes(json.dumps(payload).encode(), "application/json")

    def _bytes(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def build_state() -> dict:
    store = Store()
    try:
        return {
            "account": _account(),
            "books": _books(store),
            "trades": [_trade(row) for row in store.recent_trades()],
            "thinking": _thinking(store),
            "baseline": _baseline(store),
            "inputs": skill_report(store.c_input_rows()),
        }
    finally:
        store.close()


def _account() -> dict:
    view = get_account()
    if view is None:
        return {"status": "waiting", "balance_cents": None, "positions": [], "error": None}
    return {
        "status": "ready",
        "balance_cents": view.balance_cents,
        "error": view.error,
        "positions": [
            {"ticker": item.ticker, "side": item.side, "qty": item.qty}
            for item in view.positions
        ],
    }


def _books(store: Store) -> list[dict]:
    open_rows = store.open_trades()
    counts = store.trade_counts()
    wins = store.win_counts()
    books = []
    for model in TRADE_MODELS:
        pnl = store.realized_pnl(model)
        reserved = store.reserved_cost(model)
        positions = [
            {
                "ticker": row["ticker"],
                "side": row["side"],
                "qty": row["qty"],
                "entry_cents": row["entry_cents"],
            }
            for row in open_rows
            if row["model"] == model
        ]
        won, closed = wins.get(model, (0, 0))
        books.append({
            "model": model,
            "label": LABELS[model],
            "trades": counts.get(model, 0),
            "wins": won,
            "closed": closed,
            "cash_cents": STARTING_BANKROLL_CENTS + pnl - reserved,
            "pnl_cents": pnl,
            "positions": positions,
        })
    return books


def _trade(row) -> dict:
    return {
        "model": row["model"],
        "ticker": row["ticker"],
        "side": row["side"],
        "qty": row["qty"],
        "entry_cents": row["entry_cents"],
        "exit_cents": row["exit_cents"],
        "fee_cents": row["fee_cents"],
        "pnl_cents": row["pnl_cents"],
        "opened_ts": row["opened_ts"],
        "closed_ts": row["closed_ts"],
        "reason": row["reason"],
        "regime": row["regime"],
        "mfe_cents": row["mfe_cents"],
        "mae_cents": row["mae_cents"],
        "hold_sec": row["hold_sec"] if row["hold_sec"] is not None else hold_seconds(row["opened_ts"], row["closed_ts"]),
        "marks": row["marks"],
    }


def _thinking(store: Store) -> list[dict]:
    cash = {
        model: STARTING_BANKROLL_CENTS + store.realized_pnl(model) - store.reserved_cost(model)
        for model in TRADE_MODELS
    }
    held = {(row["model"], row["ticker"]): row for row in store.open_trades()}
    finished = {
        (model, ticker)
        for model in TRADE_MODELS
        for ticker in store.exited_tickers(model)
    }
    cards = []
    for row in store.latest_open_snapshots():
        actions = {}
        probs = {}
        for name, column in PROB_COLUMN.items():
            probability = row[column]
            probs[name] = probability
            if name == "A":
                continue
            actions[name] = _action(
                row,
                name,
                probability,
                cash[name],
                held.get((name, row["ticker"])),
                (name, row["ticker"]) in finished,
            )
        cards.append({
            "ts": row["ts"],
            "ticker": row["ticker"],
            "spot": row["spot"],
            "strike": row["strike"],
            "minutes_left": row["minutes_left"],
            "yes_bid": row["yes_bid"],
            "yes_ask": row["yes_ask"],
            "no_bid": row["no_bid"],
            "no_ask": row["no_ask"],
            "probs": probs,
            "actions": actions,
        })
    return cards


def _baseline(store: Store) -> dict:
    """Score every settled scan against the market mid, plus one row per contract."""
    scans = store.brier_rows()
    closes = store.settled_market_closes()
    models = []
    for name in ("A",) + TRADE_MODELS:
        column = PROB_COLUMN[name]
        score, count, market = _paired_brier(scans, column)
        pnl = None if name == "A" else store.realized_pnl(name)
        band = brier_market_band(scans, column)
        models.append({
            "model": name,
            "label": "market" if name == "A" else LABELS[name],
            "brier": score,
            "market_brier": market,
            "equal_brier": brier_by_market(scans, column),
            "equal_low": None if band is None else band[0],
            "equal_high": None if band is None else band[1],
            "scans": count,
            "pnl_cents": pnl,
        })
    markets = []
    for row in closes[:100]:
        outcome = row["outcome"]
        errors = {}
        probs = {}
        for name, column in PROB_COLUMN.items():
            probability = row[column]
            probs[name] = probability
            if probability is None or outcome is None:
                errors[name] = None
            else:
                gap = probability - outcome
                errors[name] = gap * gap
        markets.append({
            "ts": row["ts"],
            "ticker": row["ticker"],
            "outcome": outcome,
            "probs": probs,
            "errors": errors,
        })
    return {
        "scans": len(scans),
        "markets": len(closes),
        "models": models,
        "recent_markets": markets,
    }


def _paired_brier(rows, column: str) -> tuple[float | None, int, float | None]:
    usable = [
        row for row in rows
        if row[column] is not None and row["p_a"] is not None
    ]
    if not usable:
        return None, 0, None
    model_total = 0.0
    market_total = 0.0
    for row in usable:
        model_gap = row[column] - row["outcome"]
        market_gap = row["p_a"] - row["outcome"]
        model_total += model_gap * model_gap
        market_total += market_gap * market_gap
    count = len(usable)
    return model_total / count, count, market_total / count


def _action(row, model: str, probability, cash_cents: int, position, finished: bool) -> str:
    if probability is None:
        return "flat"
    yes_bid = row["yes_bid"] or 0
    yes_ask = row["yes_ask"] or 0
    no_bid = row["no_bid"] or 0
    no_ask = row["no_ask"] or 0
    minutes = row["minutes_left"] if row["minutes_left"] is not None else 0
    if position is not None:
        if should_exit(
            position["side"],
            position["qty"],
            probability,
            yes_bid,
            no_bid,
            exit_cushion_cents(model),
        ):
            return f"sell {position['side']}"
        return f"hold {position['side']} x{position['qty']}"
    if finished:
        return "done"
    entry = choose_entry(
        probability,
        yes_ask,
        no_ask,
        minutes,
        cash_cents,
        min_edge_cents(model),
    )
    if entry is None:
        return "flat"
    return f"buy {entry.side} x{entry.qty} @{entry.ask_cents}c"
