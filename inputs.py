"""How each Model C input lines up with the later BTC price.

Weights in config.toml are not read or changed here. A hit near 50% and a
correlation near 0 means that input is not predicting the horizon.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

HORIZONS = (30, 60)
SLACK_SEC = 15
INPUTS = (
    ("r1", "1-minute return"),
    ("r5", "5-minute return"),
    ("accel", "acceleration"),
    ("flow", "signed flow"),
    ("imbalance", "book imbalance"),
)


def skill_report(rows) -> dict:
    """Score each stored input against the spot change 30s and 60s later."""
    readings = _readings(rows)
    horizons = []
    for seconds in HORIZONS:
        paired = _forward(readings, seconds)
        horizons.append({
            "seconds": seconds,
            "pairs": len(paired),
            "spaced": _spaced([item["ts"] for item in paired], seconds),
            "inputs": _inputs(paired, seconds),
        })
    return {"readings": len(readings), "horizons": horizons}


def _readings(rows) -> list[dict]:
    parsed = []
    for row in rows:
        ts = _time(row["ts"])
        spot = row["spot"]
        if ts is None or spot is None:
            continue
        parsed.append({
            "ts": ts,
            "spot": float(spot),
            "sigma": row["sigma_1min"],
            "r1": row["c_r1"],
            "r5": row["c_r5"],
            "accel": row["c_accel"],
            "flow": row["c_flow"],
            "imbalance": row["c_imbalance"],
        })
    parsed.sort(key=lambda item: item["ts"])
    return parsed


def _forward(readings: list[dict], horizon: int) -> list[dict]:
    """Pair each reading with the next spot inside the horizon window."""
    paired = []
    later = 1
    limit = horizon + SLACK_SEC
    for index, row in enumerate(readings):
        target = row["ts"].timestamp() + horizon
        if later <= index:
            later = index + 1
        while later < len(readings) and readings[later]["ts"].timestamp() < target:
            later += 1
        if later >= len(readings):
            break
        gap = readings[later]["ts"].timestamp() - row["ts"].timestamp()
        if gap > limit:
            continue
        paired.append({
            **row,
            "forward": readings[later]["spot"] - row["spot"],
        })
    return paired


def _inputs(paired: list[dict], horizon: int) -> list[dict]:
    rows = [_score_input(name, label, paired, horizon) for name, label in INPUTS]
    rows.append(_beyond_r1(paired, horizon))
    return rows


def _score_input(name: str, label: str, paired: list[dict], horizon: int) -> dict:
    usable = [row for row in paired if row[name] is not None]
    scored = _score(
        [row[name] for row in usable],
        [row["forward"] for row in usable],
        [row["ts"] for row in usable],
        horizon,
    )
    scored["name"] = name
    scored["label"] = label
    scored["low"] = _vol_slice(usable, name, horizon, high=False)
    scored["high"] = _vol_slice(usable, name, horizon, high=True)
    return scored


def _beyond_r1(paired: list[dict], horizon: int) -> dict:
    """Acceleration after a linear fit on the 1-minute return.

    Acceleration is exactly that return minus one fifth of the 5-minute
    return, so this row is the 5-minute piece.
    """
    usable = [
        row for row in paired
        if row["accel"] is not None and row["r1"] is not None
    ]
    residual = _residual(
        [row["r1"] for row in usable],
        [row["accel"] for row in usable],
    )
    if residual is None:
        scored = _empty()
    else:
        scored = _score(
            residual,
            [row["forward"] for row in usable],
            [row["ts"] for row in usable],
            horizon,
        )
    scored["name"] = "accel_beyond_r1"
    scored["label"] = "accel beyond 1-minute"
    scored["low"] = _vol_residual(usable, horizon, high=False)
    scored["high"] = _vol_residual(usable, horizon, high=True)
    return scored


def _vol_slice(paired: list[dict], name: str, horizon: int, high: bool) -> dict:
    chosen = _vol_band(paired, high)
    return _score(
        [row[name] for row in chosen],
        [row["forward"] for row in chosen],
        [row["ts"] for row in chosen],
        horizon,
    )


def _vol_residual(paired: list[dict], horizon: int, high: bool) -> dict:
    chosen = _vol_band(paired, high)
    residual = _residual(
        [row["r1"] for row in chosen],
        [row["accel"] for row in chosen],
    )
    if residual is None:
        return _empty()
    return _score(
        residual,
        [row["forward"] for row in chosen],
        [row["ts"] for row in chosen],
        horizon,
    )


def _vol_band(paired: list[dict], high: bool) -> list[dict]:
    known = [row for row in paired if row["sigma"] is not None]
    if len(known) < 2:
        return []
    ordered = sorted(float(row["sigma"]) for row in known)
    middle = ordered[len(ordered) // 2]
    if high:
        return [row for row in known if float(row["sigma"]) > middle]
    return [row for row in known if float(row["sigma"]) <= middle]


def _score(values, forwards, times, horizon: int) -> dict:
    usable = [
        (value, forward, ts)
        for value, forward, ts in zip(values, forwards, times)
        if value is not None and forward is not None
    ]
    if not usable:
        return _empty()
    xs = [item[0] for item in usable]
    ys = [item[1] for item in usable]
    return {
        "pairs": len(usable),
        "spaced": _spaced([item[2] for item in usable], horizon),
        "hit": _hit(xs, ys),
        "corr": _corr(xs, ys),
        "slope": _slope(xs, ys),
    }


def _empty() -> dict:
    return {"pairs": 0, "spaced": 0, "hit": None, "corr": None, "slope": None}


def _hit(xs, ys) -> float | None:
    tried = 0
    hits = 0
    for value, forward in zip(xs, ys):
        if value == 0 or forward == 0:
            continue
        tried += 1
        if (value > 0) == (forward > 0):
            hits += 1
    if tried == 0:
        return None
    return hits / tried


def _corr(xs, ys) -> float | None:
    if len(xs) < 3:
        return None
    cov, vx, vy = _moments(xs, ys)
    if vx <= 0 or vy <= 0:
        return None
    return cov / math.sqrt(vx * vy)


def _slope(xs, ys) -> float | None:
    """Later dollar move per unit of the input."""
    if len(xs) < 3:
        return None
    cov, vx, _vy = _moments(xs, ys)
    if vx <= 0:
        return None
    return cov / vx


def _moments(xs, ys) -> tuple[float, float, float]:
    count = len(xs)
    mean_x = sum(xs) / count
    mean_y = sum(ys) / count
    cov = 0.0
    vx = 0.0
    vy = 0.0
    for value, forward in zip(xs, ys):
        dx = value - mean_x
        dy = forward - mean_y
        cov += dx * dy
        vx += dx * dx
        vy += dy * dy
    return cov, vx, vy


def _residual(drivers, target) -> list[float] | None:
    """Target after subtracting its linear fit on drivers."""
    if len(drivers) < 3:
        return None
    slope = _slope(drivers, target)
    if slope is None:
        return None
    mean_x = sum(drivers) / len(drivers)
    mean_y = sum(target) / len(target)
    intercept = mean_y - slope * mean_x
    return [
        value - (intercept + slope * driver)
        for driver, value in zip(drivers, target)
    ]


def _spaced(times, horizon: int) -> int:
    """How many pairs start at least one horizon apart."""
    count = 0
    next_ok = None
    for ts in times:
        stamp = ts.timestamp()
        if next_ok is not None and stamp < next_ok:
            continue
        count += 1
        next_ok = stamp + horizon
    return count


def _time(value) -> datetime | None:
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None
