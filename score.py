"""Brier scores and fee-adjusted paper PnL, plus the Kalshi account block.

    python score.py
"""

from __future__ import annotations

from account import print_account
from inputs import skill_report
from models import PROB_COLUMN, TRADE_MODELS
from store import Store


def main() -> None:
    store = Store()
    try:
        _report(store)
        print_account()
    finally:
        store.close()


def _report(store: Store) -> None:
    rows = store.brier_rows()
    print(f"settled snapshots: {len(rows)}")
    if not rows:
        print("no settled snapshots yet")
    else:
        market = _paired_brier(rows, "p_a", "p_a")
        print(f"Brier A: {market:.4f}" if market is not None else "Brier A: n/a")
        for model in TRADE_MODELS:
            column = PROB_COLUMN[model]
            score = _paired_brier(rows, column, column)
            baseline = _paired_brier(rows, column, "p_a")
            if score is None or baseline is None:
                print(f"Brier {model}: no settled snapshots")
                continue
            print(f"Brier {model}: {score:.4f}")
            _compare(model, score, baseline)

    print("closed trades:")
    closed = store.pnl_by_model()
    wins = store.win_counts()
    if not closed:
        print("  none")
    for row in closed:
        won, settled = wins.get(row["model"], (0, 0))
        rate = "n/a" if settled == 0 else f"{100 * won / settled:.0f}%"
        print(
            f"  {row['model']}: {row['trades']} trades  "
            f"{won}/{settled} wins {rate}  "
            f"pnl ${row['pnl_cents'] / 100:.2f}  "
            f"fees ${row['fee_cents'] / 100:.2f}"
        )
    print("open trades:")
    opened = store.open_counts()
    if not opened:
        print("  none")
    for row in opened:
        print(f"  {row['model']}: {row['trades']}")
    _inputs(store)


def _paired_brier(rows, require: str, column: str) -> float | None:
    """Brier of `column` on rows where `require` and p_a are both present."""
    usable = [
        row for row in rows
        if row[require] is not None and row["p_a"] is not None
    ]
    if not usable:
        return None
    total = 0.0
    for row in usable:
        gap = row[column] - row["outcome"]
        total += gap * gap
    return total / len(usable)


def _inputs(store: Store) -> None:
    report = skill_report(store.c_input_rows())
    print(f"C inputs: {report['readings']} readings")
    if not report["readings"]:
        print("  none yet")
        return
    for horizon in report["horizons"]:
        print(
            f"  {horizon['seconds']}s forward  "
            f"{horizon['pairs']} pairs  {horizon['spaced']} spaced"
        )
        for item in horizon["inputs"]:
            print(
                f"    {item['label']}: {_stat(item)}"
                f"  low {_stat(item['low'])}  high {_stat(item['high'])}"
            )


def _stat(item: dict) -> str:
    if not item["pairs"]:
        return "n/a"
    hit = "n/a" if item["hit"] is None else f"{100 * item['hit']:.0f}%"
    corr = "n/a" if item["corr"] is None else f"{item['corr']:.3f}"
    slope = "n/a" if item["slope"] is None else f"{item['slope']:.2f}"
    return f"n {item['pairs']} spaced {item['spaced']}  hit {hit}  corr {corr}  slope {slope}"


def _compare(name: str, model_score: float, market_score: float) -> None:
    if model_score < market_score:
        print(f"{name} beats the market")
    elif model_score == market_score:
        print(f"{name} ties the market")
    else:
        print(f"the market leads {name}")


if __name__ == "__main__":
    main()
