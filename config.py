"""Load config.toml and .env. This is the only reader of those files."""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.toml"
ENV_PATH = ROOT / ".env"


def _load_env(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _need(table: dict, section: str, key: str):
    if key not in table:
        raise SystemExit(f"config.toml missing {section}.{key}")
    return table[key]


@dataclass(frozen=True)
class Settings:
    poll_sec: float
    discover_sec: float
    account_sec: float
    settle_lookback_hours: float
    stale_spot_sec: float
    http_timeout: float
    live_timeout: float
    min_ev_cents: float
    exit_cushion_cents: float
    min_ask_cents: int
    max_ask_cents: int
    min_minutes: float
    max_minutes: float
    max_contracts: int
    kelly_fraction: float
    starting_bankroll_cents: int
    fee_numerator: int
    fallback_15min_vol: float
    fallback_sigma_1min: float
    sigma_floor: float
    min_vol_samples: int
    tick_window_sec: int
    close_window_sec: int
    vol_break_ratio: float
    vol_hot_ratio: float
    vol_calm_ratio: float
    c_r1: float
    c_r5: float
    c_accel: float
    c_flow: float
    c_imbalance: float
    c_min_ev_cents: float
    c_exit_cushion_cents: float
    d_pull: float
    prob_min: float
    prob_max: float
    min_settled_markets: int
    page_port: int
    db_path: Path
    config_version: str


def _load() -> Settings:
    _load_env(ENV_PATH)
    if not CONFIG_PATH.is_file():
        raise SystemExit(f"missing {CONFIG_PATH.name}")
    with CONFIG_PATH.open("rb") as handle:
        raw = tomllib.load(handle)

    loop = raw.get("loop", {})
    trade = raw.get("trade", {})
    vol = raw.get("volatility", {})
    model_c = raw.get("model_c", {})
    model_d = raw.get("model_d", {})
    prob = raw.get("probability", {})
    backtest = raw.get("backtest", {})
    page = raw.get("page", {})
    storage = raw.get("storage", {})
    identity = raw.get("identity", {})

    fallback = float(_need(vol, "volatility", "fallback_15min"))
    db_value = Path(str(_need(storage, "storage", "db")))
    db_path = db_value if db_value.is_absolute() else ROOT / db_value
    port = int(_need(page, "page", "port"))
    if port < 1 or port > 65535:
        raise SystemExit("config.toml page.port is out of range")

    return Settings(
        poll_sec=float(_need(loop, "loop", "poll_sec")),
        discover_sec=float(_need(loop, "loop", "discover_sec")),
        account_sec=float(_need(loop, "loop", "account_sec")),
        settle_lookback_hours=float(_need(loop, "loop", "settle_lookback_hours")),
        stale_spot_sec=float(_need(loop, "loop", "stale_spot_sec")),
        http_timeout=float(_need(loop, "loop", "http_timeout")),
        live_timeout=float(_need(loop, "loop", "live_timeout")),
        min_ev_cents=float(_need(trade, "trade", "min_ev_cents")),
        exit_cushion_cents=float(_need(trade, "trade", "exit_cushion_cents")),
        min_ask_cents=int(_need(trade, "trade", "min_ask_cents")),
        max_ask_cents=int(_need(trade, "trade", "max_ask_cents")),
        min_minutes=float(_need(trade, "trade", "min_minutes")),
        max_minutes=float(_need(trade, "trade", "max_minutes")),
        max_contracts=int(_need(trade, "trade", "max_contracts")),
        kelly_fraction=float(_need(trade, "trade", "kelly_fraction")),
        starting_bankroll_cents=int(round(float(_need(trade, "trade", "starting_bankroll_dollars")) * 100)),
        fee_numerator=int(_need(trade, "trade", "fee_numerator")),
        fallback_15min_vol=fallback,
        fallback_sigma_1min=fallback / math.sqrt(15.0),
        sigma_floor=float(_need(vol, "volatility", "sigma_floor")),
        min_vol_samples=int(_need(vol, "volatility", "min_samples")),
        tick_window_sec=int(_need(vol, "volatility", "tick_window_min")) * 60,
        close_window_sec=int(_need(vol, "volatility", "close_window_min")) * 60,
        vol_break_ratio=float(_need(vol, "volatility", "break_ratio")),
        vol_hot_ratio=float(_need(vol, "volatility", "hot_ratio")),
        vol_calm_ratio=float(_need(vol, "volatility", "calm_ratio")),
        c_r1=float(_need(model_c, "model_c", "r1")),
        c_r5=float(_need(model_c, "model_c", "r5")),
        c_accel=float(_need(model_c, "model_c", "accel")),
        c_flow=float(_need(model_c, "model_c", "flow")),
        c_imbalance=float(_need(model_c, "model_c", "imbalance")),
        c_min_ev_cents=float(_need(model_c, "model_c", "min_ev_cents")),
        c_exit_cushion_cents=float(_need(model_c, "model_c", "exit_cushion_cents")),
        d_pull=float(_need(model_d, "model_d", "pull")),
        prob_min=float(_need(prob, "probability", "min")),
        prob_max=float(_need(prob, "probability", "max")),
        min_settled_markets=int(_need(backtest, "backtest", "min_settled_markets")),
        page_port=port,
        db_path=db_path,
        config_version=str(_need(identity, "identity", "version")),
    )


settings = _load()
