"""Paper books for B, C, D, and E. A records the mid and never sends an order."""

from __future__ import annotations

from config import settings
from live import maybe_send
from market import Contract, TapeFeatures
from models import (
    STARTING_BANKROLL_CENTS,
    TRADE_MODELS,
    acceleration,
    choose_entry,
    exit_cushion_cents,
    fee_cents,
    lifecycle,
    vol_regime,
    vol_used_fallback,
    min_edge_cents,
    model_a,
    model_b,
    model_c,
    model_d,
    model_e,
    should_exit,
)
from store import Store

STALE_SPOT_SEC = settings.stale_spot_sec


def _vol_text(features: TapeFeatures) -> str:
    parts = []
    for value in (features.rv_1, features.rv_5, features.rv_15):
        if value is None:
            parts.append("-")
        else:
            parts.append(f"{value:.0f}")
    return "/".join(parts)


class Paper:
    def __init__(self, store: Store):
        self.store = store
        self.open: dict[tuple[str, str], dict] = {}
        self.finished: set[tuple[str, str]] = set()
        for row in store.open_trades():
            self.open[(row["model"], row["ticker"])] = dict(row)
        for model in TRADE_MODELS:
            for ticker in store.exited_tickers(model):
                self.finished.add((model, ticker))

    def on_contract(self, contract: Contract, features: TapeFeatures, index=None) -> None:
        in_window = contract.minutes_left <= 1.0
        window = features.coinbase_avg if in_window else None
        p_a = model_a(contract.yes_bid, contract.yes_ask)
        p_b, sigma = model_b(
            features.spot,
            contract.strike,
            contract.minutes_left,
            features.rv_1,
            features.rv_5,
            features.rv_15,
            window,
        )
        p_c, _sigma_c = model_c(
            features.spot,
            contract.strike,
            contract.minutes_left,
            features.rv_1,
            features.rv_5,
            features.rv_15,
            features.r1,
            features.r5,
            features.signed_flow,
            features.imbalance,
            window,
        )
        p_d, _sigma_d = model_d(
            features.spot,
            contract.strike,
            contract.minutes_left,
            features.rv_1,
            features.rv_5,
            features.rv_15,
            features.mean_5,
            window,
        )
        p_e = model_e(p_b, p_c, p_d)
        regime = vol_regime(features.rv_1, features.rv_5, features.rv_15)
        phase = lifecycle(contract.minutes_left, features.spot, contract.strike, sigma)
        fallback = vol_used_fallback(
            contract.minutes_left, features.rv_1, features.rv_5, features.rv_15
        )
        brti = brti_avg = brti_age = index_gap = None
        brti_n = None
        brti_source = None
        if index is not None:
            brti = index.brti
            brti_avg = index.brti_avg
            brti_n = index.brti_n
            brti_age = index.brti_age_sec
            brti_source = index.source
            if index.brti is not None:
                index_gap = features.spot - index.brti
        if in_window:
            coinbase_avg = features.coinbase_avg
            coinbase_n = features.coinbase_n
            coinbase_age = features.age_sec
        else:
            coinbase_avg = None
            coinbase_n = None
            coinbase_age = None
        self.store.insert_snapshot(
            ticker=contract.ticker,
            strike=contract.strike,
            spot=features.spot,
            minutes_left=contract.minutes_left,
            sigma=sigma,
            p_a=p_a,
            p_b=p_b,
            p_c=p_c,
            p_d=p_d,
            p_e=p_e,
            yes_bid=contract.yes_bid,
            yes_ask=contract.yes_ask,
            no_bid=contract.no_bid,
            no_ask=contract.no_ask,
            outcome=contract.outcome,
            sigma_1min=features.rv_1,
            c_r1=features.r1,
            c_r5=features.r5,
            c_accel=acceleration(features.r1, features.r5),
            c_flow=features.signed_flow,
            c_imbalance=features.imbalance,
            rv_1=features.rv_1,
            rv_5=features.rv_5,
            rv_15=features.rv_15,
            vol_accel=features.vol_accel,
            vol_regime=regime,
            coinbase_avg=coinbase_avg,
            coinbase_n=coinbase_n,
            coinbase_age_sec=coinbase_age,
            brti=brti,
            brti_avg=brti_avg,
            brti_n=brti_n,
            brti_age_sec=brti_age,
            brti_source=brti_source,
            index_gap=index_gap,
            rv_n_1=features.rv_n_1,
            rv_n_5=features.rv_n_5,
            rv_n_15=features.rv_n_15,
            vol_age_sec=features.age_sec,
            vol_fallback=1 if fallback else 0,
            config_version=settings.config_version,
            phase=phase,
        )
        if contract.outcome is not None:
            self.settle(contract.ticker, contract.outcome)
            return

        fresh = features.age_sec <= STALE_SPOT_SEC
        notes = []
        for model, probability in (
            ("B", p_b),
            ("C", p_c),
            ("D", p_d),
            ("E", p_e),
        ):
            note = self._mark(
                model,
                probability,
                contract,
                allow_entry=fresh,
                spot=features.spot,
                regime=regime,
            )
            if note:
                notes.append(note)
        line = (
            f"[scan] BTC {features.spot:.0f} {contract.ticker} "
            f"strike {contract.strike:.0f} {contract.minutes_left:.1f}m "
            f"A {p_a if p_a is not None else float('nan'):.2f} "
            f"B {p_b:.2f} C {p_c:.2f} D {p_d:.2f} E {p_e:.2f} "
            f"vol {regime} {_vol_text(features)}"
        )
        if notes:
            line += "  " + " ".join(notes)
        print(line, flush=True)

    def settle(self, ticker: str, outcome: int) -> None:
        updated = self.store.set_outcome(ticker, outcome)
        for model in TRADE_MODELS:
            position = self.open.get((model, ticker))
            if position is None:
                continue
            won = (position["side"] == "YES" and outcome == 1) or (
                position["side"] == "NO" and outcome == 0
            )
            payout = 100 * position["qty"] if won else 0
            pnl = payout - position["qty"] * position["entry_cents"] - position["fee_cents"]
            settle_px = 100 if won else 0
            self.store.mark_trade(
                position["id"],
                settle_px,
                settle_px,
                None,
                0,
                float(outcome),
                position["entry_cents"],
                settlement=True,
            )
            self.store.close_trade(
                position["id"],
                exit_cents=100 if won else 0,
                fee_cents=position["fee_cents"],
                pnl_cents=pnl,
                reason="settle",
            )
            del self.open[(model, ticker)]
            print(
                f"[settle] {model} {position['side']} {ticker} "
                f"outcome {'YES' if outcome == 1 else 'NO'} "
                f"pnl {pnl / 100:.2f}",
                flush=True,
            )
        if updated:
            print(f"[settle] {ticker} labeled {updated} snapshots", flush=True)

    def _mark(
        self,
        model: str,
        p_yes: float,
        contract: Contract,
        allow_entry: bool,
        spot: float,
        regime: str,
    ) -> str | None:
        key = (model, contract.ticker)
        position = self.open.get(key)
        if position is not None:
            self._observe(position, contract, p_yes, spot)
            if should_exit(
                position["side"],
                position["qty"],
                p_yes,
                contract.yes_bid,
                contract.no_bid,
                exit_cushion_cents(model),
            ):
                return self._exit(model, position, contract)
            return None
        if key in self.finished or not allow_entry:
            return None
        entry = choose_entry(
            p_yes,
            contract.yes_ask,
            contract.no_ask,
            contract.minutes_left,
            self._bankroll(model),
            min_edge_cents(model),
        )
        if entry is None:
            return None
        return self._enter(model, contract, entry, p_yes, spot, regime)

    def _observe(self, position: dict, contract: Contract, p_yes: float, spot: float) -> None:
        bid = contract.yes_bid if position["side"] == "YES" else contract.no_bid
        ask = contract.yes_ask if position["side"] == "YES" else contract.no_ask
        self.store.mark_trade(
            position["id"],
            bid,
            ask,
            spot,
            contract.minutes_left,
            p_yes,
            position["entry_cents"],
        )

    def _bankroll(self, model: str) -> int:
        equity = STARTING_BANKROLL_CENTS + self.store.realized_pnl(model)
        return equity - self.store.reserved_cost(model)

    def _enter(self, model: str, contract: Contract, entry, p_yes: float, spot: float, regime: str) -> str:
        fee = fee_cents(entry.ask_cents, entry.qty)
        trade_id = self.store.open_trade(
            model, contract.ticker, entry.side, entry.qty, entry.ask_cents, fee, regime
        )
        position = {
            "id": trade_id,
            "model": model,
            "ticker": contract.ticker,
            "side": entry.side,
            "qty": entry.qty,
            "entry_cents": entry.ask_cents,
            "fee_cents": fee,
        }
        self.open[(model, contract.ticker)] = position
        self._observe(position, contract, p_yes, spot)
        maybe_send(
            self.store, model, contract.ticker, "buy", entry.side, entry.qty, entry.ask_cents
        )
        return f"{model}:{entry.side} x{entry.qty} @{entry.ask_cents}c"

    def _exit(self, model: str, position: dict, contract: Contract) -> str:
        bid = contract.yes_bid if position["side"] == "YES" else contract.no_bid
        exit_fee = fee_cents(bid, position["qty"])
        proceeds = position["qty"] * bid - exit_fee
        cost = position["qty"] * position["entry_cents"] + position["fee_cents"]
        pnl = proceeds - cost
        self.store.close_trade(
            position["id"],
            exit_cents=bid,
            fee_cents=position["fee_cents"] + exit_fee,
            pnl_cents=pnl,
            reason="exit",
        )
        del self.open[(model, contract.ticker)]
        self.finished.add((model, contract.ticker))
        maybe_send(
            self.store,
            model,
            contract.ticker,
            "sell",
            position["side"],
            position["qty"],
            bid,
        )
        return (
            f"{model}:SELL {position['side']} x{position['qty']} "
            f"@{bid}c pnl {pnl / 100:.2f}"
        )
