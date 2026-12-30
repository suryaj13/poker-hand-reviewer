"""Equity timing on fixed spots, for before/after comparisons of equity.py.

    python scripts/bench_equity.py

Prints a markdown table: spot, equity (seed 0) and the median wall time of 3 runs. The equity
column must not change when only speed work was done.
"""

from __future__ import annotations

import statistics
import time

from handreview.equity import equity

SPOTS = [
    ("hold'em preflop, 3,000 deals", ["Ah", "Kd"], [], "holdem", 3000),
    ("hold'em flop, 3,000 deals", ["Ah", "Kd"], ["Ks", "7d", "2c"], "holdem", 3000),
    ("hold'em turn, exact", ["Ah", "Kd"], ["Ks", "7d", "2c", "9h"], "holdem", 3000),
    ("hold'em river, exact", ["Ah", "Kd"], ["Ks", "7d", "2c", "9h", "Qs"], "holdem", 3000),
    ("Omaha preflop, 1,500 deals", ["As", "Ah", "Ks", "Kh"], [], "omaha", 1500),
    ("Omaha flop, 1,500 deals", ["Jh", "Th", "4c", "3d"], ["9h", "8c", "2h"], "omaha", 1500),
    ("Omaha river, 1,500 deals", ["Jh", "Th", "4c", "3d"], ["9h", "8c", "2h", "Kd", "5h"],
     "omaha", 1500),
]


def main() -> None:
    print("| spot | equity | seconds (median of 3) |\n|---|---|---|")
    for name, hole, board, game, iters in SPOTS:
        times, eq = [], 0.0
        for _ in range(3):
            t0 = time.perf_counter()
            eq = equity(hole, board, iters=iters, seed=0, game=game)
            times.append(time.perf_counter() - t0)
        print(f"| {name} | {eq:.4f} | {statistics.median(times):.3f} |")


if __name__ == "__main__":
    main()
