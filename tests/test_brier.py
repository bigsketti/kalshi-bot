"""Equal-market Brier gives each ticker one vote."""

from __future__ import annotations

import unittest

from backtest import brier_by_market


class BrierByMarketTest(unittest.TestCase):
    def test_repeated_snapshots_do_not_outvote_one_market(self) -> None:
        rows = [
            {"ticker": "A", "outcome": 1, "p": 1.0}
            for _ in range(100)
        ]
        rows.append({"ticker": "B", "outcome": 1, "p": 0.0})
        score = brier_by_market(rows, "p")
        snapshot = sum((row["p"] - row["outcome"]) ** 2 for row in rows) / len(rows)
        self.assertAlmostEqual(score, 0.5)
        self.assertNotAlmostEqual(score, snapshot)


if __name__ == "__main__":
    unittest.main()
