"""Frozen probability models for Kalshi KXBTC15M contracts.

Same inputs always produce the same probability. Model A is the market mid
and never trades. B is a zero-drift normal model. C is B plus a clamped drift.
D fades the distance from the 5-minute average. E is the average of B, C, and D.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from config import settings

# Values come from config.toml. Names stay so the formulas read the same.
FEE_NUMERATOR = settings.fee_numerator
MIN_EV_CENTS = settings.min_ev_cents
EXIT_CUSHION_CENTS = settings.exit_cushion_cents
MIN_ASK_CENTS = settings.min_ask_cents
MAX_ASK_CENTS = settings.max_ask_cents
MIN_MINUTES = settings.min_minutes
MAX_MINUTES = settings.max_minutes
MAX_CONTRACTS = settings.max_contracts
KELLY_FRACTION = settings.kelly_fraction
STARTING_BANKROLL_CENTS = settings.starting_bankroll_cents

FALLBACK_15MIN_VOL = settings.fallback_15min_vol
FALLBACK_SIGMA_1MIN = settings.fallback_sigma_1min
SIGMA_FLOOR = settings.sigma_floor
VOL_BREAK_RATIO = settings.vol_break_ratio
VOL_HOT_RATIO = settings.vol_hot_ratio
VOL_CALM_RATIO = settings.vol_calm_ratio

C_R1 = settings.c_r1
C_R5 = settings.c_r5
C_ACCEL = settings.c_accel
C_FLOW = settings.c_flow
C_IMBALANCE = settings.c_imbalance
C_MIN_EV_CENTS = settings.c_min_ev_cents
C_EXIT_CUSHION_CENTS = settings.c_exit_cushion_cents
D_PULL = settings.d_pull

PROB_MIN = settings.prob_min
PROB_MAX = settings.prob_max

def lifecycle(minutes_left: float, spot: float, strike: float, sigma: float | None) -> str:
    """Time left on the contract, plus distance from the strike in remaining sigmas.

    This is a lifecycle tag. Volatility state is `vol_regime`.
    """
    if minutes_left > 10:
        zone = "EARLY"
    elif minutes_left > 7:
        zone = "MIDDLE"
    elif minutes_left > 4:
        zone = "LATE"
    elif minutes_left > 2:
        zone = "CRITICAL"
    else:
        zone = "TERMINAL"
    if sigma is None or sigma < 1 or spot is None or strike is None:
        return zone
    z = (spot - strike) / sigma
    return f"{zone} {z:+.1f}σ"


def vol_regime(rv_1: float | None, rv_5: float | None, rv_15: float | None) -> str:
    """Whether the short realized rate still agrees with the longer ones.

    BREAK is the unreliable case: the last minute does not match the last five.
    A flat five-minute rate with a live one-minute rate is a break, not a ratio.
    """
    if rv_5 is None or rv_15 is None:
        return "UNKNOWN"
    if rv_5 <= 0:
        if rv_1 is not None and rv_1 > 0:
            return "BREAK"
    elif rv_1 is not None and rv_1 / rv_5 >= VOL_BREAK_RATIO:
        return "BREAK"
    if rv_15 <= 0:
        if rv_5 <= 0:
            return "CALM"
        return "HOT"
    if rv_5 >= VOL_HOT_RATIO * rv_15:
        return "HOT"
    if rv_5 <= VOL_CALM_RATIO * rv_15:
        return "CALM"
    return "NORMAL"


TRADE_MODELS = ("B", "C", "D", "E")
PROB_COLUMN = {
    "A": "p_a",
    "B": "p_b",
    "C": "p_c",
    "D": "p_d",
    "E": "p_e",
}


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def clamp_prob(p: float) -> float:
    return max(PROB_MIN, min(PROB_MAX, p))


def fee_cents(price_cents: float, contracts: int) -> int:
    """Fee for a trade of `contracts` at `price_cents`."""
    if contracts <= 0 or price_cents <= 0 or price_cents >= 100:
        return 0
    p = price_cents / 100.0
    raw = FEE_NUMERATOR * contracts * p * (1.0 - p)
    return int(math.ceil(raw - 1e-9))


def ev_cents(p_side: float, ask_cents: float, contracts: int = 1) -> float:
    """Expected value in cents of buying `contracts` at `ask_cents`."""
    fee = fee_cents(ask_cents, contracts)
    return 100.0 * p_side * contracts - ask_cents * contracts - fee


def model_a(yes_bid: int, yes_ask: int) -> float | None:
    """Market mid. The Brier benchmark. This model does not trade."""
    if yes_bid > 0 and yes_ask > 0:
        return clamp_prob((yes_bid + yes_ask) / 200.0)
    if yes_ask > 0:
        return clamp_prob(yes_ask / 100.0)
    if yes_bid > 0:
        return clamp_prob(yes_bid / 100.0)
    return None


CENT_WIDTH = 0.01


def _measured(rate: float | None) -> bool:
    return rate is not None and rate > 0


def _fill(preferred: float | None, *fallback: float | None) -> float:
    """Preferred rate, else the longest lookback that exists, else the fallback."""
    if _measured(preferred):
        return preferred
    for rate in fallback:
        if _measured(rate):
            return rate
    return FALLBACK_SIGMA_1MIN


def vol_used_fallback(
    minutes_left: float,
    rv_1: float | None,
    rv_5: float | None,
    rv_15: float | None,
) -> bool:
    """True when a slice of the horizon had to use the configured fallback rate."""
    def missing(*rates: float | None) -> bool:
        return not any(_measured(rate) for rate in rates)

    if minutes_left <= 1.0:
        return missing(rv_1, rv_15, rv_5)
    if minutes_left > 0 and missing(rv_1, rv_15, rv_5):
        return True
    if minutes_left > 1.0 and missing(rv_5, rv_15, rv_1):
        return True
    if minutes_left > 5.0 and missing(rv_15, rv_5, rv_1):
        return True
    return False


def horizon_sigma(
    minutes_left: float,
    rv_1: float | None,
    rv_5: float | None,
    rv_15: float | None,
) -> float:
    """Dollar width of the price over the time still left.

    The next minute uses the 1-minute rate, the four after that use the
    5-minute rate, and the rest uses the 15-minute rate. A hot minute widens
    the near slice only.
    """
    near = _fill(rv_1, rv_15, rv_5)
    mid = _fill(rv_5, rv_15, rv_1)
    far = _fill(rv_15, rv_5, rv_1)
    minutes = max(minutes_left, 0.0)
    near_m = min(minutes, 1.0)
    mid_m = min(max(minutes - 1.0, 0.0), 4.0)
    far_m = max(minutes - 5.0, 0.0)
    variance = near * near * near_m + mid * mid * mid_m + far * far * far_m
    if variance <= 0:
        return SIGMA_FLOOR
    return max(math.sqrt(variance), SIGMA_FLOOR)


def model_b(
    spot: float,
    strike: float,
    minutes_left: float,
    rv_1: float | None,
    rv_5: float | None,
    rv_15: float | None,
    window_avg: float | None = None,
) -> tuple[float, float]:
    """P(settle above strike) from distance, time, and realized vol.

    Returns (p_yes, sigma_used). Drift is zero.
    Inside the last 60 seconds, `window_avg` is a Coinbase spot proxy for the
    60-second settlement average. The contract uses CF Benchmarks BRTI.
    """
    if minutes_left <= 1.0:
        return _window_prob(
            spot, strike, minutes_left, _fill(rv_1, rv_15, rv_5), window_avg, drift=0.0
        )
    sigma_t = horizon_sigma(minutes_left, rv_1, rv_5, rv_15)
    z = (spot - strike) / sigma_t
    return clamp_prob(normal_cdf(z)), sigma_t


def acceleration(r1: float, r5: float) -> float:
    """One-minute return minus the per-minute piece of the five-minute return.

    This is a mix of those two returns. Once both are already in the drift,
    acceleration adds no separate direction.
    """
    return r1 - (r5 / 5.0)


def model_c(
    spot: float,
    strike: float,
    minutes_left: float,
    rv_1: float | None,
    rv_5: float | None,
    rv_15: float | None,
    r1: float,
    r5: float,
    signed_flow: float,
    imbalance: float,
    window_avg: float | None = None,
) -> tuple[float, float]:
    """Model B plus a shrunk drift from returns, taker flow, and book imbalance.

    `signed_flow` and `imbalance` are in [-1, 1]. Returns (p_yes, sigma_used).
    """
    accel = acceleration(r1, r5)
    drift = (
        C_R1 * r1
        + C_R5 * r5
        + C_ACCEL * accel
        + C_FLOW * signed_flow
        + C_IMBALANCE * imbalance
    )
    if minutes_left <= 1.0:
        return _window_prob(
            spot, strike, minutes_left, _fill(rv_1, rv_15, rv_5), window_avg, drift=drift
        )
    sigma_t = horizon_sigma(minutes_left, rv_1, rv_5, rv_15)
    drift = _clamp(drift, -0.5 * sigma_t, 0.5 * sigma_t)
    z = (spot + drift - strike) / sigma_t
    return clamp_prob(normal_cdf(z)), sigma_t


def model_d(
    spot: float,
    strike: float,
    minutes_left: float,
    rv_1: float | None,
    rv_5: float | None,
    rv_15: float | None,
    mean_5: float | None,
    window_avg: float | None = None,
) -> tuple[float, float]:
    """Model B plus a pull back toward the 5-minute average.

    `mean_5` is None until the tape covers 5 minutes. The pull is then zero
    and this matches Model B. Returns (p_yes, sigma_used).
    """
    if mean_5 is None:
        drift = 0.0
    else:
        stretch = spot - mean_5
        window = min(1.0, max(minutes_left, 0.0) / 5.0)
        drift = -D_PULL * stretch * window
    if minutes_left <= 1.0:
        return _window_prob(
            spot, strike, minutes_left, _fill(rv_1, rv_15, rv_5), window_avg, drift=drift
        )
    sigma_t = horizon_sigma(minutes_left, rv_1, rv_5, rv_15)
    drift = _clamp(drift, -0.5 * sigma_t, 0.5 * sigma_t)
    z = (spot + drift - strike) / sigma_t
    return clamp_prob(normal_cdf(z)), sigma_t


def model_e(p_b: float, p_c: float, p_d: float) -> float:
    """Equal-weight average of the volatility, momentum, and reversion models."""
    return clamp_prob((p_b + p_c + p_d) / 3.0)


def prints_left(minutes_left: float) -> int:
    """Whole seconds still inside the 60-print window, capped at 60."""
    remaining = max(0.0, minutes_left) * 60.0
    return min(60, int(math.floor(remaining + 1e-9)))


def settlement_width(m: int, rate_1min: float) -> float:
    """Width of a 60-print average when `m` one-second prints are still ahead.

    Each future print is a Brownian step. The increment in second k lands in
    every later print, so the variance of the sum is m(m+1)(2m+1)/6.
    Dividing by 60 puts that sum on the full-window average.
    """
    if m <= 0 or rate_1min <= 0:
        return 0.0
    sigma_second = rate_1min / math.sqrt(60.0)
    sum_variance = m * (m + 1) * (2 * m + 1) / 6.0
    return sigma_second * math.sqrt(sum_variance) / 60.0


def _window_prob(
    spot: float,
    strike: float,
    minutes_left: float,
    rate_1min: float,
    window_avg: float | None,
    drift: float,
) -> tuple[float, float]:
    """Probability during the final 60-second average window.

    f is the fraction of the window already elapsed.
    expected = f * average_so_far + (1 - f) * spot
    The width is the 60-print sum, not the width of the remaining path alone.
    `window_avg` is the Coinbase proxy unless the caller passed something else.
    """
    f = min(1.0, max(0.0, 1.0 - minutes_left))
    average = spot if window_avg is None else window_avg
    expected = f * average + (1.0 - f) * spot
    m = prints_left(minutes_left)
    if m == 0:
        yes = round(average, 2) >= round(strike, 2)
        return clamp_prob(1.0 if yes else 0.0), 0.0
    sigma = max(settlement_width(m, rate_1min), CENT_WIDTH)
    drift = _clamp(drift, -0.5 * sigma, 0.5 * sigma)
    z = (expected + drift - strike) / sigma
    return clamp_prob(normal_cdf(z)), sigma


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class Entry:
    side: str
    qty: int
    ask_cents: int
    ev_cents: float
    p_side: float


def min_edge_cents(model: str) -> float:
    """Per-contract edge required before a book may buy."""
    if model == "C":
        return C_MIN_EV_CENTS
    return MIN_EV_CENTS


def exit_cushion_cents(model: str) -> float:
    """Extra cents the bid must clear above fair value before a book sells."""
    if model == "C":
        return C_EXIT_CUSHION_CENTS
    return EXIT_CUSHION_CENTS


def choose_entry(
    p_yes: float,
    yes_ask: int,
    no_ask: int,
    minutes_left: float,
    bankroll_cents: int,
    min_ev_cents: float | None = None,
) -> Entry | None:
    """Buy the side whose per-contract EV clears the gate, if the other gates pass."""
    if minutes_left < MIN_MINUTES or minutes_left > MAX_MINUTES:
        return None
    if bankroll_cents <= 0:
        return None

    need = MIN_EV_CENTS if min_ev_cents is None else min_ev_cents
    candidates: list[Entry] = []
    for side, p_side, ask in (
        ("YES", p_yes, yes_ask),
        ("NO", 1.0 - p_yes, no_ask),
    ):
        if ask < MIN_ASK_CENTS or ask > MAX_ASK_CENTS:
            continue
        edge = ev_cents(p_side, ask, 1)
        if edge < need:
            continue
        qty = quarter_kelly_qty(p_side, ask, bankroll_cents)
        if qty < 1:
            continue
        candidates.append(Entry(side, qty, ask, edge, p_side))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item.ev_cents)


def quarter_kelly_qty(p_side: float, ask_cents: int, bankroll_cents: int) -> int:
    """Largest qty up to 5 whose cost fits inside quarter-Kelly."""
    best = 0
    for qty in range(1, MAX_CONTRACTS + 1):
        fee = fee_cents(ask_cents, qty)
        cost = qty * ask_cents + fee
        win = qty * (100 - ask_cents) - fee
        if win <= 0 or cost > bankroll_cents:
            break
        odds = win / cost
        kelly = p_side - (1.0 - p_side) / odds
        if kelly <= 0:
            break
        if cost <= KELLY_FRACTION * kelly * bankroll_cents:
            best = qty
        else:
            break
    return best


def should_exit(
    side: str,
    qty: int,
    p_yes: float,
    yes_bid: int,
    no_bid: int,
    cushion_cents: float = 0.0,
) -> bool:
    """Sell when the bid, after the fee, is richer than fair value by the cushion."""
    if qty <= 0:
        return False
    if side == "YES":
        bid = yes_bid
        p_side = p_yes
    else:
        bid = no_bid
        p_side = 1.0 - p_yes
    if bid <= 0 or bid >= 100:
        return False
    fee = fee_cents(bid, qty)
    return (bid - (fee / qty)) > (100.0 * p_side + cushion_cents)
