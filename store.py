"""SQLite log of snapshots and paper trades."""

from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from config import settings

DB_PATH = settings.db_path
_backfill_lock = threading.Lock()
_paths_filled = False

SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (
    id INTEGER PRIMARY KEY,
    ts TEXT NOT NULL,
    ticker TEXT NOT NULL,
    strike REAL,
    spot REAL,
    minutes_left REAL,
    sigma REAL,
    p_a REAL,
    p_b REAL,
    p_c REAL,
    p_d REAL,
    p_e REAL,
    yes_bid INTEGER,
    yes_ask INTEGER,
    no_bid INTEGER,
    no_ask INTEGER,
    outcome INTEGER,
    sigma_1min REAL,
    c_r1 REAL,
    c_r5 REAL,
    c_accel REAL,
    c_flow REAL,
    c_imbalance REAL,
    rv_1 REAL,
    rv_5 REAL,
    rv_15 REAL,
    vol_accel REAL,
    vol_regime TEXT,
    coinbase_avg REAL,
    coinbase_n INTEGER,
    coinbase_age_sec REAL,
    brti REAL,
    brti_avg REAL,
    brti_n INTEGER,
    brti_age_sec REAL,
    brti_source TEXT,
    index_gap REAL,
    rv_n_1 INTEGER,
    rv_n_5 INTEGER,
    rv_n_15 INTEGER,
    vol_age_sec REAL,
    vol_fallback INTEGER,
    config_version TEXT,
    phase TEXT
);

CREATE TABLE IF NOT EXISTS paper_trades (
    id INTEGER PRIMARY KEY,
    model TEXT NOT NULL,
    ticker TEXT NOT NULL,
    side TEXT NOT NULL,
    qty INTEGER NOT NULL,
    entry_cents INTEGER NOT NULL,
    exit_cents INTEGER,
    fee_cents INTEGER NOT NULL,
    pnl_cents INTEGER,
    opened_ts TEXT NOT NULL,
    closed_ts TEXT,
    reason TEXT,
    regime TEXT,
    mfe_cents INTEGER,
    mae_cents INTEGER,
    hold_sec INTEGER
);

CREATE TABLE IF NOT EXISTS trade_marks (
    id INTEGER PRIMARY KEY,
    trade_id INTEGER NOT NULL,
    ts TEXT NOT NULL,
    bid INTEGER,
    ask INTEGER,
    spot REAL,
    minutes_left REAL,
    p_yes REAL,
    unrealized_cents INTEGER
);

CREATE TABLE IF NOT EXISTS promotions (
    model TEXT PRIMARY KEY,
    promoted_ts TEXT NOT NULL,
    brier REAL NOT NULL,
    market_brier REAL NOT NULL,
    pnl_cents INTEGER NOT NULL,
    settled_markets INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS live_control (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    enabled INTEGER NOT NULL DEFAULT 0,
    models TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS index_checks (
    id INTEGER PRIMARY KEY,
    ts TEXT NOT NULL,
    ticker TEXT NOT NULL,
    brti REAL NOT NULL,
    coinbase REAL NOT NULL,
    gap REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS snapshots_ticker ON snapshots (ticker, outcome);
CREATE INDEX IF NOT EXISTS index_checks_ticker ON index_checks (ticker, ts);
CREATE INDEX IF NOT EXISTS paper_open ON paper_trades (model, ticker, closed_ts);
CREATE INDEX IF NOT EXISTS trade_marks_trade ON trade_marks (trade_id, ts);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def hold_seconds(opened: str, closed: str | None = None) -> int | None:
    """Seconds from open until close, or until now when the trade is still open."""
    try:
        start = datetime.strptime(opened, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None
    if closed:
        try:
            end = datetime.strptime(closed, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    else:
        end = datetime.now(timezone.utc)
    return max(0, int((end - start).total_seconds()))


class Store:
    def __init__(self, path: Path | None = None):
        self.path = path or DB_PATH
        self._db = sqlite3.connect(self.path)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._migrate()
        self._seed_live()
        self._db.commit()

    def _migrate(self) -> None:
        columns = {
            row["name"]
            for row in self._db.execute("PRAGMA table_info(snapshots)")
        }
        for name in (
            "p_d",
            "p_e",
            "sigma_1min",
            "c_r1",
            "c_r5",
            "c_accel",
            "c_flow",
            "c_imbalance",
            "rv_1",
            "rv_5",
            "rv_15",
            "vol_accel",
            "coinbase_avg",
            "coinbase_age_sec",
            "brti",
            "brti_avg",
            "brti_age_sec",
            "index_gap",
            "vol_age_sec",
        ):
            if name not in columns:
                self._db.execute(f"ALTER TABLE snapshots ADD COLUMN {name} REAL")
        for name in (
            "coinbase_n",
            "brti_n",
            "rv_n_1",
            "rv_n_5",
            "rv_n_15",
            "vol_fallback",
        ):
            if name not in columns:
                self._db.execute(f"ALTER TABLE snapshots ADD COLUMN {name} INTEGER")
        for name in ("vol_regime", "brti_source", "config_version", "phase"):
            if name not in columns:
                self._db.execute(f"ALTER TABLE snapshots ADD COLUMN {name} TEXT")
        trade_columns = {
            row["name"]
            for row in self._db.execute("PRAGMA table_info(paper_trades)")
        }
        for name, kind in (
            ("regime", "TEXT"),
            ("mfe_cents", "INTEGER"),
            ("mae_cents", "INTEGER"),
            ("hold_sec", "INTEGER"),
        ):
            if name not in trade_columns:
                self._db.execute(f"ALTER TABLE paper_trades ADD COLUMN {name} {kind}")
        self._backfill_paths()

    def _backfill_paths(self) -> None:
        """Fill regime, path, and hold time for trades recorded before those columns existed."""
        global _paths_filled
        with _backfill_lock:
            if _paths_filled:
                return
            self._fill_paths()
            _paths_filled = True

    def _fill_paths(self) -> None:
        from models import lifecycle

        prob = {"B": "p_b", "C": "p_c", "D": "p_d", "E": "p_e"}
        trades = list(self._db.execute("SELECT * FROM paper_trades"))
        for trade in trades:
            if trade["hold_sec"] is None and trade["closed_ts"]:
                self._db.execute(
                    "UPDATE paper_trades SET hold_sec = ? WHERE id = ?",
                    (hold_seconds(trade["opened_ts"], trade["closed_ts"]), trade["id"]),
                )
            marks = self._db.execute(
                "SELECT COUNT(*) AS n FROM trade_marks WHERE trade_id = ?",
                (trade["id"],),
            ).fetchone()["n"]
            if marks:
                continue
            column = prob.get(trade["model"], "p_b")
            snaps = list(
                self._db.execute(
                    f"""
                    SELECT ts, spot, strike, minutes_left, sigma,
                           yes_bid, yes_ask, no_bid, no_ask, {column} AS p_model
                    FROM snapshots
                    WHERE ticker = ? AND ts >= ? AND (? IS NULL OR ts <= ?)
                    ORDER BY id
                    """,
                    (trade["ticker"], trade["opened_ts"], trade["closed_ts"], trade["closed_ts"]),
                )
            )
            mfe = None
            mae = None
            regime = trade["regime"]
            rows = []
            for snap in snaps:
                if regime is None and snap["spot"] is not None and snap["strike"] is not None:
                    regime = lifecycle(
                        snap["minutes_left"] or 0,
                        snap["spot"],
                        snap["strike"],
                        snap["sigma"],
                    )
                bid = snap["yes_bid"] if trade["side"] == "YES" else snap["no_bid"]
                ask = snap["yes_ask"] if trade["side"] == "YES" else snap["no_ask"]
                if bid is None or bid <= 0 or bid >= 100:
                    continue
                unrealized = int(bid) - int(trade["entry_cents"])
                mfe = unrealized if mfe is None else max(mfe, unrealized)
                mae = unrealized if mae is None else min(mae, unrealized)
                rows.append((
                    trade["id"], snap["ts"], bid, ask, snap["spot"],
                    snap["minutes_left"], snap["p_model"], unrealized,
                ))
            if trade["reason"] == "settle" and trade["exit_cents"] is not None:
                unrealized = int(trade["exit_cents"]) - int(trade["entry_cents"])
                mfe = unrealized if mfe is None else max(mfe, unrealized)
                mae = unrealized if mae is None else min(mae, unrealized)
                rows.append((
                    trade["id"], trade["closed_ts"], trade["exit_cents"], trade["exit_cents"],
                    None, 0, None, unrealized,
                ))
            if rows:
                self._db.executemany(
                    """
                    INSERT INTO trade_marks (
                        trade_id, ts, bid, ask, spot, minutes_left, p_yes, unrealized_cents
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            if mfe is not None or regime is not None:
                self._db.execute(
                    """
                    UPDATE paper_trades
                    SET mfe_cents = COALESCE(?, mfe_cents),
                        mae_cents = COALESCE(?, mae_cents),
                        regime = COALESCE(regime, ?)
                    WHERE id = ?
                    """,
                    (mfe, mae, regime, trade["id"]),
                )

    def close(self) -> None:
        self._db.close()

    def insert_snapshot(
        self,
        ticker: str,
        strike: float,
        spot: float,
        minutes_left: float,
        sigma: float,
        p_a: float | None,
        p_b: float,
        p_c: float,
        p_d: float,
        p_e: float,
        yes_bid: int,
        yes_ask: int,
        no_bid: int,
        no_ask: int,
        outcome: int | None = None,
        ts: str | None = None,
        sigma_1min: float | None = None,
        c_r1: float | None = None,
        c_r5: float | None = None,
        c_accel: float | None = None,
        c_flow: float | None = None,
        c_imbalance: float | None = None,
        rv_1: float | None = None,
        rv_5: float | None = None,
        rv_15: float | None = None,
        vol_accel: float | None = None,
        vol_regime: str | None = None,
        coinbase_avg: float | None = None,
        coinbase_n: int | None = None,
        coinbase_age_sec: float | None = None,
        brti: float | None = None,
        brti_avg: float | None = None,
        brti_n: int | None = None,
        brti_age_sec: float | None = None,
        brti_source: str | None = None,
        index_gap: float | None = None,
        rv_n_1: int | None = None,
        rv_n_5: int | None = None,
        rv_n_15: int | None = None,
        vol_age_sec: float | None = None,
        vol_fallback: int | None = None,
        config_version: str | None = None,
        phase: str | None = None,
    ) -> None:
        self._db.execute(
            """
            INSERT INTO snapshots (
                ts, ticker, strike, spot, minutes_left, sigma,
                p_a, p_b, p_c, p_d, p_e,
                yes_bid, yes_ask, no_bid, no_ask, outcome,
                sigma_1min, c_r1, c_r5, c_accel, c_flow, c_imbalance,
                rv_1, rv_5, rv_15, vol_accel, vol_regime,
                coinbase_avg, coinbase_n, coinbase_age_sec,
                brti, brti_avg, brti_n, brti_age_sec, brti_source, index_gap,
                rv_n_1, rv_n_5, rv_n_15, vol_age_sec, vol_fallback,
                config_version, phase
            ) VALUES (
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?
            )
            """,
            (
                ts or utc_now(),
                ticker,
                strike,
                spot,
                minutes_left,
                sigma,
                p_a,
                p_b,
                p_c,
                p_d,
                p_e,
                yes_bid,
                yes_ask,
                no_bid,
                no_ask,
                outcome,
                sigma_1min,
                c_r1,
                c_r5,
                c_accel,
                c_flow,
                c_imbalance,
                rv_1,
                rv_5,
                rv_15,
                vol_accel,
                vol_regime,
                coinbase_avg,
                coinbase_n,
                coinbase_age_sec,
                brti,
                brti_avg,
                brti_n,
                brti_age_sec,
                brti_source,
                index_gap,
                rv_n_1,
                rv_n_5,
                rv_n_15,
                vol_age_sec,
                vol_fallback,
                config_version,
                phase,
            ),
        )
        self._db.commit()

    def insert_index_check(
        self,
        ts: str,
        ticker: str,
        brti: float,
        coinbase: float,
        gap: float,
    ) -> None:
        """One BRTI print paired with the Coinbase spot fetched beside it."""
        self._db.execute(
            """
            INSERT INTO index_checks (ts, ticker, brti, coinbase, gap)
            VALUES (?, ?, ?, ?, ?)
            """,
            (ts, ticker, brti, coinbase, gap),
        )
        self._db.commit()

    def c_input_rows(self) -> list[sqlite3.Row]:
        """One BTC reading per timestamp that stored Model C's inputs."""
        return list(
            self._db.execute(
                """
                SELECT s.ts, s.spot, s.sigma_1min,
                       s.c_r1, s.c_r5, s.c_accel, s.c_flow, s.c_imbalance
                FROM snapshots s
                INNER JOIN (
                    SELECT MIN(id) AS id
                    FROM snapshots
                    WHERE c_r1 IS NOT NULL
                    GROUP BY ts
                ) one ON s.id = one.id
                ORDER BY s.ts
                """
            )
        )

    def set_outcome(self, ticker: str, outcome: int) -> int:
        cursor = self._db.execute(
            """
            UPDATE snapshots
            SET outcome = ?
            WHERE ticker = ? AND outcome IS NULL
            """,
            (outcome, ticker),
        )
        self._db.commit()
        return cursor.rowcount

    def open_trade(
        self,
        model: str,
        ticker: str,
        side: str,
        qty: int,
        entry_cents: int,
        fee_cents: int,
        regime: str | None = None,
        ts: str | None = None,
    ) -> int:
        cursor = self._db.execute(
            """
            INSERT INTO paper_trades (
                model, ticker, side, qty, entry_cents, fee_cents, opened_ts, regime
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (model, ticker, side, qty, entry_cents, fee_cents, ts or utc_now(), regime),
        )
        self._db.commit()
        return int(cursor.lastrowid)

    def mark_trade(
        self,
        trade_id: int,
        bid: int,
        ask: int | None,
        spot: float | None,
        minutes_left: float | None,
        p_yes: float | None,
        entry_cents: int,
        *,
        settlement: bool = False,
        ts: str | None = None,
    ) -> None:
        """Record the price after entry and stretch MFE and MAE. Both are cents per contract versus entry."""
        if not settlement and (bid is None or bid <= 0 or bid >= 100):
            return
        unrealized = int(bid) - int(entry_cents)
        self._db.execute(
            """
            INSERT INTO trade_marks (
                trade_id, ts, bid, ask, spot, minutes_left, p_yes, unrealized_cents
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (trade_id, ts or utc_now(), bid, ask, spot, minutes_left, p_yes, unrealized),
        )
        self._db.execute(
            """
            UPDATE paper_trades
            SET mfe_cents = CASE
                    WHEN mfe_cents IS NULL OR ? > mfe_cents THEN ?
                    ELSE mfe_cents
                END,
                mae_cents = CASE
                    WHEN mae_cents IS NULL OR ? < mae_cents THEN ?
                    ELSE mae_cents
                END
            WHERE id = ?
            """,
            (unrealized, unrealized, unrealized, unrealized, trade_id),
        )
        self._db.commit()

    def close_trade(
        self,
        trade_id: int,
        exit_cents: int,
        fee_cents: int,
        pnl_cents: int,
        reason: str,
        ts: str | None = None,
    ) -> None:
        closed = ts or utc_now()
        opened = self._db.execute(
            "SELECT opened_ts FROM paper_trades WHERE id = ?",
            (trade_id,),
        ).fetchone()
        held = hold_seconds(opened["opened_ts"], closed) if opened else None
        self._db.execute(
            """
            UPDATE paper_trades
            SET exit_cents = ?, fee_cents = ?, pnl_cents = ?, closed_ts = ?, reason = ?,
                hold_sec = ?
            WHERE id = ?
            """,
            (exit_cents, fee_cents, pnl_cents, closed, reason, held, trade_id),
        )
        self._db.commit()

    def open_trades(self) -> list[sqlite3.Row]:
        return list(
            self._db.execute(
                """
                SELECT * FROM paper_trades
                WHERE closed_ts IS NULL
                ORDER BY id
                """
            )
        )

    def realized_pnl(self, model: str) -> int:
        row = self._db.execute(
            """
            SELECT COALESCE(SUM(pnl_cents), 0) AS pnl
            FROM paper_trades
            WHERE model = ? AND pnl_cents IS NOT NULL
            """,
            (model,),
        ).fetchone()
        return int(row["pnl"])

    def reserved_cost(self, model: str) -> int:
        row = self._db.execute(
            """
            SELECT COALESCE(SUM(qty * entry_cents + fee_cents), 0) AS reserved
            FROM paper_trades
            WHERE model = ? AND closed_ts IS NULL
            """,
            (model,),
        ).fetchone()
        return int(row["reserved"])

    def unsettled_tickers(self, since: str) -> list[str]:
        """Tickers still unlabeled since `since`, plus any ticker with an open trade."""
        rows = self._db.execute(
            """
            SELECT DISTINCT ticker FROM snapshots
            WHERE outcome IS NULL AND ts >= ?
            UNION
            SELECT ticker FROM paper_trades WHERE closed_ts IS NULL
            """,
            (since,),
        )
        return [row["ticker"] for row in rows]

    def brier_rows(self) -> list[sqlite3.Row]:
        return list(
            self._db.execute(
                """
                SELECT p_a, p_b, p_c, p_d, p_e, outcome, ticker
                FROM snapshots
                WHERE outcome IS NOT NULL
                  AND p_a IS NOT NULL
                """
            )
        )

    def exited_tickers(self, model: str) -> set[str]:
        """Contracts this book has already sold and will not enter again."""
        rows = self._db.execute(
            """
            SELECT DISTINCT ticker
            FROM paper_trades
            WHERE model = ? AND reason = 'exit'
            """,
            (model,),
        )
        return {row["ticker"] for row in rows}

    def win_counts(self) -> dict[str, tuple[int, int]]:
        """Closed trades with a positive PnL, and the number of closed trades."""
        rows = self._db.execute(
            """
            SELECT
                model,
                SUM(CASE WHEN pnl_cents > 0 THEN 1 ELSE 0 END) AS wins,
                COUNT(*) AS closed
            FROM paper_trades
            WHERE pnl_cents IS NOT NULL
            GROUP BY model
            """
        )
        return {row["model"]: (int(row["wins"]), int(row["closed"])) for row in rows}

    def trade_counts(self) -> dict[str, int]:
        rows = self._db.execute(
            """
            SELECT model, COUNT(*) AS trades
            FROM paper_trades
            GROUP BY model
            """
        )
        return {row["model"]: int(row["trades"]) for row in rows}

    def pnl_by_model(self) -> list[sqlite3.Row]:
        return list(
            self._db.execute(
                """
                SELECT
                    model,
                    COUNT(*) AS trades,
                    SUM(pnl_cents) AS pnl_cents,
                    SUM(fee_cents) AS fee_cents
                FROM paper_trades
                WHERE pnl_cents IS NOT NULL
                GROUP BY model
                ORDER BY model
                """
            )
        )

    def settled_snapshots(self) -> list[sqlite3.Row]:
        return list(
            self._db.execute(
                """
                SELECT ts, ticker, minutes_left, p_a, p_b, p_c, p_d, p_e,
                       yes_bid, yes_ask, no_bid, no_ask, outcome
                FROM snapshots
                WHERE outcome IS NOT NULL
                ORDER BY ts, id
                """
            )
        )

    def feature_snapshots(self) -> list[sqlite3.Row]:
        """Settled scans that can score one Model C input against the outcome."""
        return list(
            self._db.execute(
                """
                SELECT ts, ticker, spot, strike, minutes_left, sigma, outcome,
                       c_r1, c_r5, c_flow, c_imbalance, p_b, p_c, config_version
                FROM snapshots
                WHERE outcome IS NOT NULL
                  AND spot IS NOT NULL
                  AND strike IS NOT NULL
                ORDER BY ts, id
                """
            )
        )

    def _seed_live(self) -> None:
        """Copy the env flags once. After that the status page owns the switch."""
        row = self._db.execute("SELECT id FROM live_control WHERE id = 1").fetchone()
        if row is not None:
            return
        enabled = 1 if os.environ.get("KALSHI_LIVE") == "1" else 0
        names = []
        for part in os.environ.get("KALSHI_LIVE_MODELS", "").split(","):
            name = part.strip().upper()
            if name in ("B", "C", "D", "E") and name not in names:
                names.append(name)
        self._db.execute(
            "INSERT INTO live_control (id, enabled, models) VALUES (1, ?, ?)",
            (enabled, ",".join(names)),
        )

    def live_enabled(self) -> bool:
        row = self._db.execute("SELECT enabled FROM live_control WHERE id = 1").fetchone()
        return bool(row and row["enabled"])

    def live_model_names(self) -> set[str]:
        row = self._db.execute("SELECT models FROM live_control WHERE id = 1").fetchone()
        if row is None or not row["models"]:
            return set()
        return {part.strip().upper() for part in row["models"].split(",") if part.strip()}

    def set_live(self, enabled: bool, models: list[str]) -> None:
        names = []
        for name in models:
            upper = name.strip().upper()
            if upper and upper not in names:
                names.append(upper)
        self._db.execute(
            """
            INSERT INTO live_control (id, enabled, models) VALUES (1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                enabled = excluded.enabled,
                models = excluded.models
            """,
            (1 if enabled else 0, ",".join(names)),
        )
        self._db.commit()

    def is_promoted(self, model: str) -> bool:
        row = self._db.execute(
            "SELECT 1 FROM promotions WHERE model = ?",
            (model,),
        ).fetchone()
        return row is not None

    def promote(
        self,
        model: str,
        brier: float,
        market_brier: float,
        pnl_cents: int,
        settled_markets: int,
        ts: str | None = None,
    ) -> None:
        self._db.execute(
            """
            INSERT INTO promotions (
                model, promoted_ts, brier, market_brier, pnl_cents, settled_markets
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(model) DO UPDATE SET
                promoted_ts = excluded.promoted_ts,
                brier = excluded.brier,
                market_brier = excluded.market_brier,
                pnl_cents = excluded.pnl_cents,
                settled_markets = excluded.settled_markets
            """,
            (model, ts or utc_now(), brier, market_brier, pnl_cents, settled_markets),
        )
        self._db.commit()

    def recent_trades(self, limit: int = 50) -> list[sqlite3.Row]:
        return list(
            self._db.execute(
                """
                SELECT t.*,
                       (SELECT COUNT(*) FROM trade_marks m WHERE m.trade_id = t.id) AS marks
                FROM paper_trades t
                ORDER BY t.id DESC
                LIMIT ?
                """,
                (limit,),
            )
        )

    def settled_market_closes(self) -> list[sqlite3.Row]:
        """Last stored read of each settled contract, newest first."""
        return list(
            self._db.execute(
                """
                SELECT s.ts, s.ticker, s.outcome, s.spot, s.strike,
                       s.p_a, s.p_b, s.p_c, s.p_d, s.p_e
                FROM snapshots s
                INNER JOIN (
                    SELECT ticker, MAX(id) AS id
                    FROM snapshots
                    WHERE outcome IS NOT NULL AND p_a IS NOT NULL
                    GROUP BY ticker
                ) latest ON s.id = latest.id
                ORDER BY s.ts DESC
                """
            )
        )

    def latest_open_snapshots(self) -> list[sqlite3.Row]:
        return list(
            self._db.execute(
                """
                SELECT s.*
                FROM snapshots s
                INNER JOIN (
                    SELECT ticker, MAX(id) AS id
                    FROM snapshots
                    WHERE outcome IS NULL
                    GROUP BY ticker
                ) latest ON s.id = latest.id
                ORDER BY s.minutes_left
                """
            )
        )

    def open_counts(self) -> list[sqlite3.Row]:
        return list(
            self._db.execute(
                """
                SELECT model, COUNT(*) AS trades
                FROM paper_trades
                WHERE closed_ts IS NULL
                GROUP BY model
                ORDER BY model
                """
            )
        )
