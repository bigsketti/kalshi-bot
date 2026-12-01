"""Local status page. Listens on 127.0.0.1 only."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from account import configured
from backtest import brier_by_market, brier_market_band, promotion_blockers, replay
from config import settings
from inputs import skill_report
from models import (
    C_ACCEL,
    C_FLOW,
    C_IMBALANCE,
    C_R1,
    C_R5,
    D_PULL,
    FALLBACK_SIGMA_1MIN,
    FEE_NUMERATOR,
    KELLY_FRACTION,
    MAX_ASK_CENTS,
    MAX_CONTRACTS,
    MAX_MINUTES,
    MIN_ASK_CENTS,
    MIN_EV_CENTS,
    MIN_MINUTES,
    PROB_COLUMN,
    PROB_MAX,
    PROB_MIN,
    SIGMA_FLOOR,
    STARTING_BANKROLL_CENTS,
    TRADE_MODELS,
    VOL_BREAK_RATIO,
    VOL_CALM_RATIO,
    VOL_HOT_RATIO,
    _measured,
    choose_entry,
    ev_cents,
    exit_cushion_cents,
    fee_cents,
    min_edge_cents,
    prints_left,
    quarter_kelly_qty,
    should_exit,
)
from state import get_account
from store import Store, hold_seconds

INDEX = Path(__file__).resolve().parent / "static" / "index.html"
HOST = "127.0.0.1"
LABELS = {
    "A": "market",
    "B": "volatility",
    "C": "momentum",
    "D": "reversion",
    "E": "combined",
}
REGIME_TEXT = {
    "BREAK": "Vol regime is BREAK. The last minute does not agree with the last five.",
    "HOT": "Vol regime is HOT. The 5-minute rate is high versus the 15-minute rate.",
    "CALM": "Vol regime is CALM. The 5-minute rate is quiet versus the 15-minute rate.",
    "NORMAL": "Vol regime is NORMAL. The short and long realized rates agree.",
    "UNKNOWN": "Vol regime is UNKNOWN. A longer realized rate is missing.",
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

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/api/live":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 4096:
            self._json({"error": "expected a small JSON body"}, 400)
            return
        try:
            payload = json.loads(self.rfile.read(length))
        except json.JSONDecodeError:
            self._json({"error": "unreadable JSON"}, 400)
            return
        try:
            self._json(save_live(payload))
        except ValueError as exc:
            self._json({"error": str(exc)}, 400)

    def log_message(self, fmt: str, *args) -> None:
        return

    def _json(self, payload: dict, status: int = 200) -> None:
        self._bytes(json.dumps(payload).encode(), "application/json", status)

    def _bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def build_state() -> dict:
    store = Store()
    try:
        snaps = store.latest_open_snapshots()
        return {
            "account": _account(),
            "books": _books(store, snaps),
            "trades": [_trade(row) for row in store.recent_trades(200)],
            "thinking": _thinking(store, snaps),
            "baseline": _baseline(store),
            "inputs": skill_report(store.c_input_rows()),
            "reference": _reference(),
            "live": _live(store),
        }
    finally:
        store.close()


_gate_cache: dict = {"at": 0.0, "blockers": {}}


def save_live(payload: dict) -> dict:
    """Arm the account switch. A book must already have a promotions row."""
    if not isinstance(payload, dict):
        raise ValueError("expected an object")
    raw = payload.get("models") or []
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise ValueError("models must be a list of book names")
    chosen = []
    for item in raw:
        name = item.strip().upper()
        if name not in TRADE_MODELS:
            raise ValueError(f"{name} is not a trading book")
        if name not in chosen:
            chosen.append(name)
    store = Store()
    try:
        promoted = [name for name in chosen if store.is_promoted(name)]
        enabled = bool(payload.get("enabled"))
        if enabled:
            refused = [name for name in chosen if name not in promoted]
            if refused:
                raise ValueError(
                    "Not promoted: " + ", ".join(refused) + ". Run promote.py for each one first."
                )
        store.set_live(enabled, promoted)
        return _live(store)
    finally:
        store.close()


def _live(store: Store) -> dict:
    armed = store.live_model_names()
    blockers = _promotion_blockers(store)
    models = []
    for name in TRADE_MODELS:
        promoted = store.is_promoted(name)
        models.append({
            "model": name,
            "label": LABELS[name],
            "promoted": promoted,
            "armed": name in armed,
            "blockers": [] if promoted else blockers.get(name, []),
        })
    return {
        "enabled": store.live_enabled(),
        "credentials": configured(),
        "models": models,
    }


def _promotion_blockers(store: Store) -> dict[str, list[str]]:
    now = time.monotonic()
    cached = _gate_cache["blockers"]
    if cached and now - _gate_cache["at"] < 15:
        return cached
    try:
        results = replay(store)
    except Exception as exc:
        return {name: [f"gate could not be read: {exc}"] for name in TRADE_MODELS}
    blockers = {name: promotion_blockers(results[name]) for name in TRADE_MODELS}
    _gate_cache["at"] = now
    _gate_cache["blockers"] = blockers
    return blockers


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


def _books(store: Store, snaps) -> list[dict]:
    open_rows = store.open_trades()
    counts = store.trade_counts()
    wins = store.win_counts()
    quotes = {row["ticker"]: row for row in snaps}
    books = []
    for model in TRADE_MODELS:
        pnl = store.realized_pnl(model)
        reserved = store.reserved_cost(model)
        profile = _model_profile(model)
        positions = []
        for row in open_rows:
            if row["model"] != model:
                continue
            quote = quotes.get(row["ticker"])
            bid = None
            if quote is not None:
                bid = quote["yes_bid"] if row["side"] == "YES" else quote["no_bid"]
            mark = None
            if bid:
                mark = row["qty"] * (bid - row["entry_cents"])
            positions.append({
                "id": row["id"],
                "ticker": row["ticker"],
                "side": row["side"],
                "qty": row["qty"],
                "entry_cents": row["entry_cents"],
                "fee_cents": row["fee_cents"],
                "opened_ts": row["opened_ts"],
                "regime": row["regime"],
                "mfe_cents": row["mfe_cents"],
                "mae_cents": row["mae_cents"],
                "bid_cents": bid,
                "mark_cents": mark,
            })
        won, closed = wins.get(model, (0, 0))
        books.append({
            "model": model,
            "label": profile["label"],
            "summary": profile["summary"],
            "weights": profile["weights"],
            "rules": _rules(model),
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
        "id": row["id"],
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


def _thinking(store: Store, snaps) -> list[dict]:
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
    for row in snaps:
        age = _cell(row, "vol_age_sec")
        stale = age is not None and age > settings.stale_spot_sec
        actions = {}
        for name in TRADE_MODELS:
            actions[name] = _decision(
                row,
                name,
                row[PROB_COLUMN[name]],
                cash[name],
                held.get((name, row["ticker"])),
                (name, row["ticker"]) in finished,
                stale,
            )
        cards.append({
            "ts": row["ts"],
            "ticker": row["ticker"],
            "spot": row["spot"],
            "strike": row["strike"],
            "minutes_left": row["minutes_left"],
            "sigma": _cell(row, "sigma"),
            "phase": _cell(row, "phase"),
            "vol_regime": _cell(row, "vol_regime"),
            "config_version": _cell(row, "config_version"),
            "tape_age_sec": age,
            "stale": stale,
            "yes_bid": row["yes_bid"],
            "yes_ask": row["yes_ask"],
            "no_bid": row["no_bid"],
            "no_ask": row["no_ask"],
            "context": _context_lines(row, stale),
            "models": _model_views(row),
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


def _decision(row, model: str, probability, cash_cents: int, position, finished: bool, stale: bool) -> dict:
    """Same gates as the paper loop, plus the sentence that names the one that bound."""
    yes_bid = row["yes_bid"] or 0
    yes_ask = row["yes_ask"] or 0
    no_bid = row["no_bid"] or 0
    no_ask = row["no_ask"] or 0
    minutes = row["minutes_left"] if row["minutes_left"] is not None else 0.0
    empty = {"label": "flat", "detail": "No probability on this scan.", "blockers": [], "sides": []}
    if probability is None:
        return empty
    if position is not None:
        return _held(model, probability, position, yes_bid, no_bid)
    if finished:
        return {
            "label": "done",
            "detail": "This book already closed a trade on this contract and will not enter again.",
            "blockers": ["already traded"],
            "sides": [],
        }
    need = min_edge_cents(model)
    sides = _sides(probability, yes_ask, no_ask, cash_cents, need)
    window_ok = MIN_MINUTES <= minutes <= MAX_MINUTES
    entry = None
    if window_ok and cash_cents > 0:
        entry = choose_entry(probability, yes_ask, no_ask, minutes, cash_cents, need)
    if entry is not None and stale:
        return {
            "label": "wait",
            "detail": (
                f"Would buy {entry.side} x{entry.qty} at {entry.ask_cents}c "
                f"({entry.ev_cents:.1f}c of edge per contract). "
                f"The spot is older than {settings.stale_spot_sec:.0f}s, so the book is waiting."
            ),
            "blockers": ["stale spot"],
            "sides": sides,
        }
    if entry is not None:
        return {
            "label": f"buy {entry.side} x{entry.qty} @{entry.ask_cents}c",
            "detail": (
                f"{entry.side} at {entry.ask_cents}c is worth {entry.p_side * 100:.1f}c to this book. "
                f"After the fee the edge is {entry.ev_cents:.1f}c per contract, "
                f"above the {need:.0f}c gate. Quarter-Kelly buys {entry.qty}."
            ),
            "blockers": [],
            "sides": sides,
        }
    if not window_ok:
        detail = (
            f"{minutes:.1f} minutes left is outside the "
            f"{MIN_MINUTES:g}–{MAX_MINUTES:g} minute entry window."
        )
        blockers = ["outside the entry window"]
    elif cash_cents <= 0:
        detail = "This book has no cash left to buy with."
        blockers = ["no cash"]
    else:
        detail = "Neither side clears the ask, the edge, and the size gate together."
        blockers = ["no side clears"]
    return {"label": "flat", "detail": detail, "blockers": blockers, "sides": sides}


def _held(model: str, probability: float, position, yes_bid: int, no_bid: int) -> dict:
    side = position["side"]
    qty = position["qty"]
    bid = yes_bid if side == "YES" else no_bid
    p_side = probability if side == "YES" else 1.0 - probability
    fair = 100.0 * p_side
    cushion = exit_cushion_cents(model)
    if bid <= 0 or bid >= 100:
        detail = (
            f"Holding {side} x{qty} from {position['entry_cents']}c. "
            "There is no bid to sell into."
        )
    else:
        net = bid - (fee_cents(bid, qty) / qty)
        if should_exit(side, qty, probability, yes_bid, no_bid, cushion):
            return {
                "label": f"sell {side}",
                "detail": (
                    f"The {side} bid is {bid}c. After the fee that is {net:.1f}c, "
                    f"above fair value {fair:.1f}c plus the {cushion:.0f}c cushion."
                ),
                "blockers": [],
                "sides": [],
            }
        detail = (
            f"Holding {side} x{qty} from {position['entry_cents']}c. "
            f"The bid nets {net:.1f}c. This book sells only above {fair + cushion:.1f}c."
        )
    return {
        "label": f"hold {side} x{qty}",
        "detail": detail,
        "blockers": [],
        "sides": [],
    }


def _sides(p_yes: float, yes_ask: int, no_ask: int, cash_cents: int, need: float) -> list[dict]:
    rows = []
    for side, p_side, ask in (("YES", p_yes, yes_ask), ("NO", 1.0 - p_yes, no_ask)):
        edge = None
        qty = None
        if ask <= 0 or ask >= 100:
            note = f"No usable {side} ask."
        elif ask < MIN_ASK_CENTS or ask > MAX_ASK_CENTS:
            edge = ev_cents(p_side, ask, 1)
            note = f"Ask {ask}c is outside {MIN_ASK_CENTS}–{MAX_ASK_CENTS}c."
        else:
            edge = ev_cents(p_side, ask, 1)
            qty = quarter_kelly_qty(p_side, ask, cash_cents) if cash_cents > 0 else 0
            if edge < need:
                note = f"Edge {edge:.1f}c is below the {need:.0f}c gate."
            elif qty < 1:
                note = "Quarter-Kelly size is zero at this price and cash."
            else:
                note = f"Clears the gate. Quarter-Kelly buys {qty}."
        rows.append({
            "side": side,
            "p_side": p_side,
            "ask_cents": ask,
            "edge_cents": edge,
            "qty": qty,
            "note": note,
        })
    return rows


def _context_lines(row, stale: bool) -> list[str]:
    lines = []
    spot = _cell(row, "spot")
    strike = _cell(row, "strike")
    sigma = _cell(row, "sigma")
    minutes = _cell(row, "minutes_left")
    minutes = 0.0 if minutes is None else float(minutes)
    if spot is not None and strike is not None:
        gap = spot - strike
        place = "above" if gap >= 0 else "below"
        text = f"Spot is {_usd(abs(gap))} {place} the strike ({_usd(spot)} versus {_usd(strike)})."
        if sigma not in (None, 0) and minutes > 1.0:
            text += f" That is {(spot - strike) / sigma:+.2f}σ against a width of {_usd(sigma)}."
        lines.append(text)
    phase = _cell(row, "phase")
    if phase:
        lines.append(f"Phase is {phase}.")
    regime = _cell(row, "vol_regime")
    if regime:
        lines.append(REGIME_TEXT.get(regime, f"Vol regime is {regime}."))
    lines.append(_vol_line(row))
    lines.extend(_width_lines(row, minutes, sigma))
    index_line = _index_line(row, minutes)
    if index_line:
        lines.append(index_line)
    age = _cell(row, "vol_age_sec")
    if age is not None:
        if stale:
            lines.append(
                f"Spot is {age:.0f}s old, past the {settings.stale_spot_sec:.0f}s limit, "
                "so no book will open a new trade."
            )
        else:
            lines.append(f"Spot is {age:.0f}s old.")
    if _cell(row, "vol_fallback"):
        lines.append("At least one slice of the width used the configured fallback rate.")
    version = _cell(row, "config_version")
    if version:
        lines.append(f"This scan is config {version}.")
    return lines


def _vol_line(row) -> str:
    parts = [
        _rate_text("1-minute", _cell(row, "rv_1"), _cell(row, "rv_n_1")),
        _rate_text("5-minute", _cell(row, "rv_5"), _cell(row, "rv_n_5")),
        _rate_text("15-minute", _cell(row, "rv_15"), _cell(row, "rv_n_15")),
    ]
    return "Realized vol: " + ". ".join(parts) + "."


def _rate_text(label: str, rate, count) -> str:
    if not _measured(rate):
        return f"{label} not measured"
    extra = "" if count is None else f" over {int(count)} intervals"
    return f"{label} {_usd(rate, 0)}/√min{extra}"


def _width_lines(row, minutes: float, sigma) -> list[str]:
    rv_1 = _cell(row, "rv_1")
    rv_5 = _cell(row, "rv_5")
    rv_15 = _cell(row, "rv_15")
    if minutes <= 1.0:
        left = prints_left(minutes)
        if left == 0:
            return ["The settlement window is finished. YES if the rounded average is at or above the rounded strike."]
        rate, source, _fallback = _pick(rv_1, (rv_15, rv_5), ("1-minute rate", "15-minute rate", "5-minute rate"))
        text = (
            f"{left} one-second prints are still ahead. "
            f"The width of the 60-print average uses the {source} ({_usd(rate, 0)}/√min)."
        )
        if sigma is not None:
            text += f" Stored width is {_usd(sigma)}."
        average = _cell(row, "coinbase_avg")
        spot = _cell(row, "spot")
        if spot is not None:
            used = spot if average is None else average
            frac = min(1.0, max(0.0, 1.0 - minutes))
            expected = frac * used + (1.0 - frac) * spot
            if average is None:
                text += " No Coinbase prints in the window yet, so the expected price is the spot."
            else:
                text += (
                    f" The minute is {frac * 100:.0f}% complete. "
                    f"Coinbase proxy average {_usd(average)}, expected settlement {_usd(expected)}."
                )
        return [text]
    near, near_from, _near_fb = _pick(rv_1, (rv_15, rv_5), ("1-minute rate", "15-minute rate", "5-minute rate"))
    mid, mid_from, _mid_fb = _pick(rv_5, (rv_15, rv_1), ("5-minute rate", "15-minute rate", "1-minute rate"))
    far, far_from, _far_fb = _pick(rv_15, (rv_5, rv_1), ("15-minute rate", "5-minute rate", "1-minute rate"))
    floor = f"The floor is {_usd(SIGMA_FLOOR, 0)}."
    if near_from == mid_from == far_from:
        text = (
            "Outside the last minute the width is the horizon sigma. "
            f"Every slice uses the {near_from} ({_usd(near, 0)}/√min). "
            + floor
        )
    else:
        text = (
            "Outside the last minute the width is the horizon sigma. "
            f"The next minute uses the {near_from} ({_usd(near, 0)}/√min), "
            f"the four after that use the {mid_from} ({_usd(mid, 0)}/√min), "
            f"and the rest uses the {far_from} ({_usd(far, 0)}/√min). "
            + floor
        )
    return [text]


def _index_line(row, minutes: float) -> str | None:
    if minutes > 1.0:
        return None
    source = _cell(row, "brti_source")
    if source == "official":
        gap = _cell(row, "index_gap")
        gap_text = "" if gap is None else f" Spot minus that print is {_usd(gap)}."
        return (
            f"Official BRTI print {_usd(_cell(row, 'brti'))}, "
            f"average {_usd(_cell(row, 'brti_avg'))} over {_cell(row, 'brti_n')} prints. "
            f"Coinbase window {_usd(_cell(row, 'coinbase_avg'))}.{gap_text} "
            "The probability still uses the Coinbase proxy."
        )
    if source == "unavailable":
        return "The settlement minute is open and the official index feed has no prints yet. The probability uses the Coinbase proxy."
    return "The settlement minute is open. An official index reading was not stored on this scan."


def _model_views(row) -> list[dict]:
    probs = {name: row[column] for name, column in PROB_COLUMN.items()}
    views = []
    for name in ("A", "B", "C", "D", "E"):
        profile = _model_profile(name)
        views.append({
            "model": name,
            "label": profile["label"],
            "summary": profile["summary"],
            "probability": probs[name],
            "lines": _model_lines(name, row, probs),
            "terms": _c_terms(row) if name == "C" else [],
            "drift": _c_drift(row) if name == "C" else None,
        })
    return views


def _model_lines(name: str, row, probs: dict) -> list[str]:
    if name == "A":
        bid = row["yes_bid"] or 0
        ask = row["yes_ask"] or 0
        if bid and ask:
            return [f"Yes mid is ({bid}c + {ask}c) / 2. A never trades."]
        if ask:
            return [f"No bid, so A uses the ask, {ask}c. A never trades."]
        if bid:
            return [f"No ask, so A uses the bid, {bid}c. A never trades."]
        return ["The yes book is empty, so A has no probability."]
    if name == "B":
        return ["Drift is zero. P(YES) is the normal cdf of distance divided by the width above, clamped between 1% and 99%."]
    if name == "C":
        lines = [
            "Each weight below multiplies that input. The sum is a dollar drift, then clamped to half the width.",
            "Acceleration is the 1-minute return minus one fifth of the 5-minute return, so it repeats those two.",
        ]
        if probs["B"] is not None and probs["C"] is not None:
            lines.append(f"B is {probs['B'] * 100:.1f}%. With this drift, C is {probs['C'] * 100:.1f}%.")
        return lines
    if name == "D":
        lines = [f"Pull weight is {D_PULL:g}. It fades the distance from the 5-minute average, and it shrinks once fewer than 5 minutes remain."]
        if probs["B"] is not None and probs["D"] is not None:
            delta = (probs["D"] - probs["B"]) * 100.0
            if abs(delta) < 0.05:
                lines.append("D matches B on this scan, so the pull is about zero.")
            else:
                place = "higher" if delta > 0 else "lower"
                lines.append(
                    f"D is {abs(delta):.1f} points {place} than B. "
                    "That gap is the pull. The 5-minute average itself is not stored."
                )
        return lines
    if probs["B"] is None or probs["C"] is None or probs["D"] is None or probs["E"] is None:
        return ["E is the equal average of B, C, and D. One of them is missing on this scan."]
    return [
        f"E is ({probs['B'] * 100:.1f}% + {probs['C'] * 100:.1f}% + {probs['D'] * 100:.1f}%) / 3 "
        f"= {probs['E'] * 100:.1f}%. A is not in the average."
    ]


def _c_terms(row) -> list[dict]:
    specs = (
        ("1-minute return", C_R1, _cell(row, "c_r1")),
        ("5-minute return", C_R5, _cell(row, "c_r5")),
        ("acceleration", C_ACCEL, _cell(row, "c_accel")),
        ("signed flow", C_FLOW, _cell(row, "c_flow")),
        ("book imbalance", C_IMBALANCE, _cell(row, "c_imbalance")),
    )
    terms = []
    for label, weight, value in specs:
        contribution = None if value is None else weight * float(value)
        terms.append({
            "label": label,
            "weight": weight,
            "value": value,
            "contribution": contribution,
        })
    return terms


def _c_drift(row) -> dict:
    sigma = _cell(row, "sigma")
    values = (
        (C_R1, _cell(row, "c_r1")),
        (C_R5, _cell(row, "c_r5")),
        (C_ACCEL, _cell(row, "c_accel")),
        (C_FLOW, _cell(row, "c_flow")),
        (C_IMBALANCE, _cell(row, "c_imbalance")),
    )
    if any(value is None for _weight, value in values) or sigma is None:
        return {"raw": None, "limit": None, "used": None}
    raw = sum(weight * float(value) for weight, value in values)
    limit = 0.5 * float(sigma)
    return {"raw": raw, "limit": limit, "used": max(-limit, min(limit, raw))}


def _pick(preferred, alts, names: tuple[str, ...]) -> tuple[float, str, bool]:
    if _measured(preferred):
        return float(preferred), names[0], False
    for rate, name in zip(alts, names[1:]):
        if _measured(rate):
            return float(rate), name, False
    return FALLBACK_SIGMA_1MIN, "configured fallback", True


def _model_profile(model: str) -> dict:
    if model == "A":
        weights = [
            {"name": "Yes mid", "value": "(bid + ask) / 2"},
            {"name": "Trades", "value": "none"},
        ]
        summary = "The Kalshi yes mid. This is the baseline and it never trades."
    elif model == "B":
        weights = [
            {"name": "Next minute", "value": "1-minute realized rate"},
            {"name": "Minutes 2–5", "value": "5-minute realized rate"},
            {"name": "After 5 minutes", "value": "15-minute realized rate"},
            {"name": "Missing rate", "value": f"fallback {_usd(FALLBACK_SIGMA_1MIN, 0)} per √minute"},
            {"name": "Width floor", "value": f"{_usd(SIGMA_FLOOR, 0)} outside the last minute, one cent inside it"},
            {"name": "Last minute", "value": "60-print average. The mean stays the Coinbase proxy."},
        ]
        summary = "No drift. P(YES) is how many sigmas spot sits above the strike over the time still left."
    elif model == "C":
        weights = [
            {"name": "1-minute return", "value": f"{C_R1:g} per dollar"},
            {"name": "5-minute return", "value": f"{C_R5:g} per dollar"},
            {"name": "Acceleration", "value": f"{C_ACCEL:g} per dollar"},
            {"name": "Signed flow", "value": f"{C_FLOW:g} dollars at full flow"},
            {"name": "Book imbalance", "value": f"{C_IMBALANCE:g} dollars when the book is one-sided"},
            {"name": "Drift cap", "value": "half of the width"},
            {"name": "Minimum edge", "value": f"{min_edge_cents('C'):.0f}c"},
            {"name": "Exit cushion", "value": f"{exit_cushion_cents('C'):.0f}c"},
        ]
        summary = "B's width, plus a clamped drift from returns, acceleration, taker flow, and the book imbalance."
    elif model == "D":
        weights = [
            {"name": "Pull", "value": f"{D_PULL:g}"},
            {"name": "Stretch", "value": "spot minus the 5-minute average"},
            {"name": "Time scale", "value": "minutes left / 5, capped at 1"},
            {"name": "Drift cap", "value": "half of the width"},
        ]
        summary = "B's width, with a pull back toward the 5-minute average. With no average yet, D matches B."
    else:
        weights = [
            {"name": "B", "value": "1/3"},
            {"name": "C", "value": "1/3"},
            {"name": "D", "value": "1/3"},
        ]
        summary = "The equal average of B, C, and D. A is left out."
    return {"model": model, "label": LABELS[model], "summary": summary, "weights": weights}


def _rules(model: str) -> list[str]:
    return [
        f"Enter only with {MIN_MINUTES:g}–{MAX_MINUTES:g} minutes left.",
        f"The ask has to sit between {MIN_ASK_CENTS}c and {MAX_ASK_CENTS}c.",
        f"Per-contract edge after fees must clear {min_edge_cents(model):.0f}c.",
        f"Size is {KELLY_FRACTION:g} of Kelly, and never more than {MAX_CONTRACTS} contracts.",
        f"Sell when the bid, after the fee, is more than {exit_cushion_cents(model):.0f}c above fair value.",
        f"A spot older than {settings.stale_spot_sec:.0f}s blocks a new entry.",
        "One trade per contract. After an exit, the book stays out.",
    ]


def _reference() -> dict:
    return {
        "version": settings.config_version,
        "models": [_model_profile(name) for name in ("A", "B", "C", "D", "E")],
        "gates": [
            {"name": "Entry window", "value": f"{MIN_MINUTES:g}–{MAX_MINUTES:g} minutes left"},
            {"name": "Ask", "value": f"{MIN_ASK_CENTS}–{MAX_ASK_CENTS}c"},
            {"name": "Edge", "value": f"{MIN_EV_CENTS:.0f}c after fees. C uses {min_edge_cents('C'):.0f}c."},
            {"name": "Size", "value": f"{KELLY_FRACTION:g} Kelly, max {MAX_CONTRACTS}"},
            {"name": "Exit", "value": f"bid after fees above fair value by {exit_cushion_cents('B'):.0f}c"},
            {"name": "Stale tape", "value": f"no new entry when spot is older than {settings.stale_spot_sec:.0f}s"},
            {"name": "Bankroll", "value": f"${STARTING_BANKROLL_CENTS / 100:.0f} paper cash per book"},
            {"name": "Fee", "value": f"ceil({FEE_NUMERATOR} x contracts x price x (1 - price)) cents"},
            {"name": "Clamp", "value": f"{PROB_MIN:.0%} to {PROB_MAX:.0%}"},
        ],
        "regimes": [
            {"name": "BREAK", "value": f"1-minute rate at least {VOL_BREAK_RATIO:g}× the 5-minute rate"},
            {"name": "HOT", "value": f"5-minute rate at least {VOL_HOT_RATIO:g}× the 15-minute rate"},
            {"name": "CALM", "value": f"5-minute rate at most {VOL_CALM_RATIO:g}× the 15-minute rate"},
            {"name": "NORMAL", "value": "between calm and hot"},
            {"name": "UNKNOWN", "value": "a longer rate is missing"},
        ],
    }


def _cell(row, name: str):
    try:
        return row[name]
    except (KeyError, IndexError):
        return None


def _usd(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"${abs(float(value)):,.{digits}f}"
