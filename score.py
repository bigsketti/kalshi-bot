"""Brier scores and fee-adjusted paper PnL, plus the Kalshi account block.

    python score.py
"""

from __future__ import annotations

from account import print_account
from backtest import brier_by_market, brier_market_band
from config import settings
from inputs import skill_report
from models import PROB_COLUMN, TRADE_MODELS, clamp_prob, normal_cdf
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
        _equal_line(rows, "p_a", "A")
        for model in TRADE_MODELS:
            column = PROB_COLUMN[model]
            score = _paired_brier(rows, column, column)
            baseline = _paired_brier(rows, column, "p_a")
            if score is None or baseline is None:
                print(f"Brier {model}: no settled snapshots")
                continue
            print(f"Brier {model}: {score:.4f}")
            _equal_line(rows, column, model)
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
    _feature_report(store)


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


def _equal_line(rows, column: str, label: str) -> None:
    score = brier_by_market(rows, column)
    band = brier_market_band(rows, column)
    text = "n/a" if score is None else f"{score:.4f}"
    span = "" if band is None else f"  band {band[0]:.4f} to {band[1]:.4f}"
    print(f"equal-market {label}: {text}{span}")


def _feature_report(store: Store) -> None:
    """One Model C term at a time, on a later block than the one left unused."""
    rows = list(store.feature_snapshots())
    splits = _market_splits(rows)
    if splits is None:
        print("feature split: fewer than 4 settled markets")
        return
    _explore, compare, holdout = splits
    compare_rows = [row for row in rows if row["ticker"] in compare]
    print(f"feature compare markets: {len(compare)}")
    terms = (
        ("c_r1", "r1", settings.c_r1),
        ("c_r5", "r5", settings.c_r5),
        ("c_flow", "flow", settings.c_flow),
        ("c_imbalance", "imbalance", settings.c_imbalance),
    )
    for column, label, coef in terms:
        scored = _one_term_rows(compare_rows, column, coef)
        score = brier_by_market(scored, "term")
        text = "n/a" if score is None else f"{score:.4f}"
        print(f"one-term {label} equal-market Brier: {text}")
    print("acceleration is r1 minus r5/5, so it is not scored as its own term")
    holdout_rows = [row for row in rows if row["ticker"] in holdout]
    groups: dict[str, list] = {}
    for row in holdout_rows:
        version = row["config_version"] or "unversioned"
        groups.setdefault(version, []).append(row)
    print(f"holdout markets: {len(holdout)}  config {settings.config_version}")
    for version, group in groups.items():
        for column, label in (("p_b", "B"), ("p_c", "C")):
            score = brier_by_market(group, column)
            band = brier_market_band(group, column)
            text = "n/a" if score is None else f"{score:.4f}"
            span = "" if band is None else f"  band {band[0]:.4f} to {band[1]:.4f}"
            print(f"holdout {version} model {label} equal-market Brier: {text}{span}")


def _market_splits(rows) -> tuple[set[str], set[str], set[str]] | None:
    first: dict[str, str] = {}
    for row in rows:
        ticker = row["ticker"]
        ts = row["ts"] or ""
        if ticker not in first or ts < first[ticker]:
            first[ticker] = ts
    ordered = sorted(first, key=lambda ticker: (first[ticker], ticker))
    count = len(ordered)
    if count < 4:
        return None
    explore_end = count // 2
    compare_end = explore_end + count // 4
    return (
        set(ordered[:explore_end]),
        set(ordered[explore_end:compare_end]),
        set(ordered[compare_end:]),
    )


def _one_term_rows(rows, column: str, coef: float) -> list[dict]:
    built = []
    for row in rows:
        feature = row[column]
        sigma = row["sigma"]
        spot = row["spot"]
        strike = row["strike"]
        outcome = row["outcome"]
        if (
            feature is None
            or sigma is None
            or sigma <= 0
            or spot is None
            or strike is None
            or outcome is None
        ):
            continue
        drift = max(-0.5 * sigma, min(0.5 * sigma, coef * feature))
        probability = clamp_prob(normal_cdf((spot + drift - strike) / sigma))
        built.append({
            "ticker": row["ticker"],
            "outcome": outcome,
            "term": probability,
        })
    return built


def _compare(name: str, model_score: float, market_score: float) -> None:
    if model_score < market_score:
        print(f"{name} beats the market")
    elif model_score == market_score:
        print(f"{name} ties the market")
    else:
        print(f"the market leads {name}")


if __name__ == "__main__":
    main()
