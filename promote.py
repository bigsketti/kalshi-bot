"""Write a promotions row after the backtest gate passes.

    python promote.py B

The status page can then arm that book. This file is the only way to write the row.
"""

from __future__ import annotations

import sys

from backtest import promotion_blockers, replay
from models import TRADE_MODELS
from store import Store


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1].upper() not in TRADE_MODELS:
        names = ", ".join(TRADE_MODELS)
        print(f"usage: python promote.py MODEL  ({names})")
        return 2
    model = sys.argv[1].upper()
    store = Store()
    try:
        stats = replay(store)[model]
        blockers = promotion_blockers(stats)
        if blockers or stats.brier is None or stats.market_brier is None:
            print(f"{model} stays off the live path")
            for reason in blockers:
                print(f"  {reason}")
            return 1
        store.promote(
            model,
            brier=stats.brier,
            market_brier=stats.market_brier,
            pnl_cents=stats.pnl_cents,
            settled_markets=stats.markets,
        )
    finally:
        store.close()
    print(f"{model} promoted. Arm it on the status page to send orders.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
