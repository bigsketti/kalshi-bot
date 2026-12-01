"""Boundary checks for the 60-print settlement width and the tape windows."""

from __future__ import annotations

import math
import unittest
from datetime import datetime, timezone

from market import Tape
from models import (
    CENT_WIDTH,
    PROB_MAX,
    PROB_MIN,
    _window_prob,
    prints_left,
    settlement_width,
)


def _discrete(m: int, rate_1min: float) -> float:
    sigma_second = rate_1min / math.sqrt(60.0)
    return sigma_second * math.sqrt(m * (m + 1) * (2 * m + 1) / 6.0) / 60.0


def _continuous(m: int, rate_1min: float) -> float:
    sigma_second = rate_1min / math.sqrt(60.0)
    return sigma_second * (m ** 1.5) / (60.0 * math.sqrt(3.0))


class SettlementWidthTest(unittest.TestCase):
    def test_prints_left_matches_whole_seconds(self) -> None:
        for remaining in (60, 30, 6, 1, 0):
            self.assertEqual(prints_left(remaining / 60.0), remaining)

    def test_width_matches_the_discrete_sum(self) -> None:
        rate = 60.0
        for remaining in (60, 30, 6, 1):
            got = settlement_width(remaining, rate)
            self.assertAlmostEqual(got, _discrete(remaining, rate))
        self.assertEqual(settlement_width(0, rate), 0.0)

    def test_large_m_stays_near_the_continuous_width(self) -> None:
        rate = 60.0
        for remaining in (60, 30):
            discrete = settlement_width(remaining, rate)
            continuous = _continuous(remaining, rate)
            self.assertLess(abs(discrete - continuous) / continuous, 0.03)

    def test_finished_average_resolves_on_the_rounded_cent(self) -> None:
        tie, width = _window_prob(100.0, 100.0, 0.0, 10.0, 100.0, 0.0)
        below, _width = _window_prob(100.0, 100.01, 0.0, 10.0, 100.0, 0.0)
        self.assertEqual(tie, PROB_MAX)
        self.assertEqual(below, PROB_MIN)
        self.assertEqual(width, 0.0)
        still, used = _window_prob(100.0, 100.0, 1.0 / 60.0, 10.0, None, 0.0)
        self.assertGreaterEqual(used, CENT_WIDTH)
        self.assertGreater(still, PROB_MIN)
        self.assertLess(still, PROB_MAX)


class TapeWindowTest(unittest.TestCase):
    def test_coinbase_window_excludes_the_opening_boundary(self) -> None:
        tape = Tape()
        close = datetime.fromtimestamp(100, timezone.utc)
        tape.ticks.append((40.0, 1.0))
        tape.ticks.append((41.0, 3.0))
        tape.ticks.append((100.0, 5.0))
        average, count = tape.coinbase_window(close, 100.0)
        self.assertEqual(count, 2)
        self.assertEqual(average, 4.0)

    def test_wide_gap_withholds_the_rate(self) -> None:
        tape = Tape()
        tape.updated_at = 100.0
        tape.ticks.append((40.0, 100.0))
        tape.ticks.append((41.0, 101.0))
        tape.ticks.append((42.0, 102.0))
        tape.ticks.append((100.0, 102.0))
        realized = tape.realized(100.0, 60.0)
        self.assertIsNone(realized.rate)

    def test_four_intervals_match_the_root_mean_square(self) -> None:
        tape = Tape()
        tape.updated_at = 40.0
        prices = (100.0, 101.0, 99.0, 102.0, 100.0)
        for index, price in enumerate(prices):
            tape.ticks.append((index * 10.0, price))
        realized = tape.realized(40.0, 40.0)
        self.assertAlmostEqual(realized.rate, math.sqrt(27.0))
        self.assertEqual(realized.count, 4)


if __name__ == "__main__":
    unittest.main()
