"""Replay settled snapshots with the same entry, exit, and fee rules as the paper books.

    python backtest.py

This does not write promotions and does not send orders.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from config import settings
from models import (
    PROB_COLUMN,
    STARTING_BANKROLL_CENTS,
    TRADE_MODELS,
    choose_entry,
    exit_cushion_cents,
    fee_cents,
    min_edge_cents,
    should_exit,
)
from store import Store

MIN_SETTLED_MARKETS = settings.min_settled_markets


@dataclass
class ModelReplay:
    markets: int
    snapshots: int
    brier: float | None
    market_brier: float | None
    equal_brier: float | None
    pnl_cents: int
    trades: int


def replay(store: Store) -> dict[str, ModelReplay]:
    rows = store.settled_snapshots()
    return {model: _replay_model(rows, model) for model in TRADE_MODELS}


def promotion_blockers(stats: ModelReplay) -> list[str]:
    """Reasons this model stays off the live path. Empty when the gate is open."""
    blockers = []
    if stats.markets < MIN_SETTLED_MARKETS:
        blockers.append(
            f"{stats.markets} settled markets with this model; {MIN_SETTLED_MARKETS} required"
        )
    if stats.brier is None or stats.market_brier is None:
        blockers.append("no settled snapshots for this model")
    elif stats.brier >= stats.market_brier:
        blockers.append(
            f"the market leads on Brier ({stats.market_brier:.4f} vs {stats.brier:.4f})"
        )
    if stats.pnl_cents <= 0:
        blockers.append(f"replay PnL is ${stats.pnl_cents / 100:.2f}")
    return blockers


def _replay_model(rows, model: str) -> ModelReplay:
    column = PROB_COLUMN[model]
    usable = [row for row in rows if row[column] is not None and row["p_a"] is not None]
    markets = len({row["ticker"] for row in usable})
    brier = _brier(usable, column)
    market_brier = _brier(usable, "p_a")
    equal_brier = brier_by_market(usable, column)
    pnl, trades = _walk(rows, column, model)
    return ModelReplay(markets, len(usable), brier, market_brier, equal_brier, pnl, trades)


def _brier(rows, column: str) -> float | None:
    if not rows:
        return None
    total = 0.0
    for row in rows:
        gap = row[column] - row["outcome"]
        total += gap * gap
    return total / len(rows)


def brier_by_market(rows, column: str) -> float | None:
    """Mean of each market's mean squared error. One market, one vote."""
    grouped: dict[str, list[float]] = {}
    for row in rows:
        probability = row[column]
        outcome = row["outcome"]
        ticker = row["ticker"]
        if probability is None or outcome is None or not ticker:
            continue
        gap = probability - outcome
        grouped.setdefault(str(ticker), []).append(gap * gap)
    if not grouped:
        return None
    means = [sum(errors) / len(errors) for errors in grouped.values()]
    return sum(means) / len(means)


def brier_market_band(
    rows,
    column: str,
    draws: int = 1000,
    seed: int = 0,
) -> tuple[float, float] | None:
    """2.5% and 97.5% of the equal-market Brier when markets are redrawn."""
    grouped: dict[str, list[float]] = {}
    for row in rows:
        probability = row[column]
        outcome = row["outcome"]
        ticker = row["ticker"]
        if probability is None or outcome is None or not ticker:
            continue
        gap = probability - outcome
        grouped.setdefault(str(ticker), []).append(gap * gap)
    keys = list(grouped)
    if len(keys) < 2:
        return None
    rng = random.Random(seed)
    width = len(keys)
    stats = []
    for _ in range(draws):
        total = 0.0
        for _draw in range(width):
            errors = grouped[keys[rng.randrange(width)]]
            total += sum(errors) / len(errors)
        stats.append(total / width)
    stats.sort()
    last = len(stats) - 1
    return stats[int(0.025 * last)], stats[int(0.975 * last)]


def _walk(rows, column: str, model: str) -> tuple[int, int]:
    """One shared bankroll, one open position per ticker, in snapshot time order."""
    closed_pnl = 0
    trades = 0
    open_positions: dict[str, dict] = {}
    finished: set[str] = set()
    outcomes: dict[str, int] = {}
    cushion = exit_cushion_cents(model)
    min_edge = min_edge_cents(model)

    for row in rows:
        ticker = row["ticker"]
        outcomes[ticker] = row["outcome"]
        probability = row[column]
        if probability is None:
            continue
        position = open_positions.get(ticker)
        if position is not None:
            if should_exit(
                position["side"],
                position["qty"],
                probability,
                row["yes_bid"] or 0,
                row["no_bid"] or 0,
                cushion,
            ):
                closed_pnl += _exit_pnl(position, row)
                del open_positions[ticker]
                finished.add(ticker)
                trades += 1
            continue
        if ticker in finished:
            continue
        entry = choose_entry(
            probability,
            row["yes_ask"] or 0,
            row["no_ask"] or 0,
            row["minutes_left"] or 0,
            _available(closed_pnl, open_positions),
            min_edge,
        )
        if entry is None:
            continue
        open_positions[ticker] = {
            "side": entry.side,
            "qty": entry.qty,
            "entry_cents": entry.ask_cents,
            "fee_cents": fee_cents(entry.ask_cents, entry.qty),
        }

    for ticker, position in open_positions.items():
        closed_pnl += _settle_pnl(position, outcomes[ticker])
        trades += 1
    return closed_pnl, trades


def _available(closed_pnl: int, open_positions: dict[str, dict]) -> int:
    reserved = sum(
        pos["qty"] * pos["entry_cents"] + pos["fee_cents"]
        for pos in open_positions.values()
    )
    return STARTING_BANKROLL_CENTS + closed_pnl - reserved


def _exit_pnl(position: dict, row) -> int:
    bid = row["yes_bid"] if position["side"] == "YES" else row["no_bid"]
    exit_fee = fee_cents(bid or 0, position["qty"])
    proceeds = position["qty"] * (bid or 0) - exit_fee
    cost = position["qty"] * position["entry_cents"] + position["fee_cents"]
    return proceeds - cost


def _settle_pnl(position: dict, outcome: int) -> int:
    won = (position["side"] == "YES" and outcome == 1) or (
        position["side"] == "NO" and outcome == 0
    )
    payout = 100 * position["qty"] if won else 0
    return payout - position["qty"] * position["entry_cents"] - position["fee_cents"]


def main() -> None:
    store = Store()
    try:
        _report(replay(store))
    finally:
        store.close()


def _report(results: dict[str, ModelReplay]) -> None:
    for model, stats in results.items():
        brier = "n/a" if stats.brier is None else f"{stats.brier:.4f}"
        market = "n/a" if stats.market_brier is None else f"{stats.market_brier:.4f}"
        equal = "n/a" if stats.equal_brier is None else f"{stats.equal_brier:.4f}"
        print(
            f"{model}: markets {stats.markets}  snapshots {stats.snapshots}  "
            f"Brier {brier}  market {market}  equal-market {equal}  "
            f"replay ${stats.pnl_cents / 100:.2f}  trades {stats.trades}"
        )
        blockers = promotion_blockers(stats)
        if blockers:
            for reason in blockers:
                print(f"  {reason}")
        else:
            print("  gate open")


if __name__ == "__main__":
    main()
