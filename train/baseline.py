"""A deliberately tiny reference point: logistic regression on a handful of numbers from the spot.

If a few dozen weights get close to a language model, the leaderboard should say so. It sees what
the "read" prompt gives a model: the made hand, equity against a random hand, the price of the
call, who the opponent is and how the river was bet. It never sees the opponent's actual range.

    python train/baseline.py --train 'data/train-*.jsonl'
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load
from handreview import bench

HANDS = ["high card", "pair", "two pair", "trips", "straight", "flush", "full house", "quads", "straight flush"]
VILLAINS = ["nit", "station", "tag", "maniac", "balanced"]


def features(spot: dict) -> list[float]:
    river = spot["streets"]["river"]
    last = river[-1] if river else ""
    bet = spot["to_call_bb"] / max(spot["pot_bb"] - spot["to_call_bb"], 0.1)   # bet as a share of the pot before it
    hand = [float(spot["made_hand"] == h) for h in HANDS]
    who = [float(spot["villain"] == v) for v in VILLAINS]
    base = [spot["equity_vs_random"], spot["need_equity"], spot["equity_vs_random"] - spot["need_equity"],
            min(bet, 3.0), float("raises" in last), float(len(river) > 1),
            float(spot["hero_position"].startswith("button")), min(spot["pot_bb"], 200) / 100]
    # the same hand strength means different things against different opponents
    cross = [w * x for w in who for x in (spot["equity_vs_random"], float("raises" in last), min(bet, 3.0))]
    return [1.0, *base, *hand, *who, *cross]


def cell_weights(spots: list[dict]) -> np.ndarray:
    """The test set has as many "call" as "fold" spots per opponent; real play is about 70% fold.
    Weight the training spots to the same even mix so the model is not just learning to fold."""
    cells: dict[tuple, int] = {}
    for s in spots:
        cells[(s["villain"], s["best"])] = cells.get((s["villain"], s["best"]), 0) + 1
    w = np.array([1.0 / cells[(s["villain"], s["best"])] for s in spots])
    return w / w.sum()


def fit(x: np.ndarray, y: np.ndarray, sw: np.ndarray, steps: int = 6000, lr: float = 0.5, l2: float = 1e-3) -> np.ndarray:
    w = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-x @ w))
        w -= lr * (x.T @ ((p - y) * sw) + l2 * w)
    return w


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True, help="glob of training .jsonl shards")
    ap.add_argument("--out", default="bench/results/baseline-logreg.json")
    args = ap.parse_args(argv)

    test = bench.load_spots()
    train, counts = load([Path(p) for p in glob.glob(args.train)], test)
    x = np.array([features(s) for s in train])
    y = np.array([float(s["best"] == "call") for s in train])
    mu, sd = x.mean(0), x.std(0) + 1e-9
    mu[0], sd[0] = 0.0, 1.0
    w = fit((x - mu) / sd, y, cell_weights(train))
    xt = (np.array([features(s) for s in test]) - mu) / sd
    calls = [float(v > 0) for v in xt @ w]
    summary = bench.summarize(test, calls)
    summary |= {"no_answer": 0, "median_seconds": 0.0}
    out = {"model": f"logistic regression, {len(w)} weights", "note": f"not a language model; trained on {len(train):,} spots",
           "weights": len(w), "train_spots": counts, "conditions": {"read": summary}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("accuracy", "ev_loss_bb", "ev_loss_ci95", "call_rate")}
                     | {"weights": len(w), **counts}, indent=1))


if __name__ == "__main__":
    main()
