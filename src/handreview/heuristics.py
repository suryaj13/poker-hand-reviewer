"""A library of poker heuristics that is measured, not just quoted.

Each card in heuristics/library.json is a rule of thumb written in plain words with its sources.
Each card also has a test here, `APPLIES`, that says which river spots it is about. For cards that
give a direct instruction (call or fold), `measure` checks the instruction against max-exploit's
exact answer on thousands of practice spots, so every such rule carries a record: how often it
came up and how often following it was right against these opponent bots.

Retrieval is two-stage. First the structured match: only cards whose test fits the spot are
candidates, ranked by their measured record. Then text search (BM25 from rag-eval-engine) orders
the cards that explain rather than instruct. `coach_notes` turns the result into the lines a
model sees in the benchmark's "coach" prompt.

    handreview-heuristics measure --train 'data/train-*.jsonl'
    handreview-heuristics player  --train 'data/train-*.jsonl'
    handreview-heuristics show nit-12
"""
from __future__ import annotations

import argparse
import functools
import glob
import json
import sys
from pathlib import Path

from .spotfacts import describe, facts

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "heuristics" / "library.json"
MEASURED = ROOT / "heuristics" / "measured.json"
PASSIVE, REGULAR = ("nit", "station"), ("tag", "balanced")
BIG_HANDS = ("straight", "flush", "full house", "quads", "straight flush")


def _scary(f: dict) -> bool:
    """A four-card flush or straight is out and hero does not have it."""
    return (f["four_flush"] and not f["hero_has_flush"]) or (f["four_straight"] and f["made_hand"] not in BIG_HANDS)


# Which spots each card is about. Only what the player can see goes in (see spotfacts.facts).
APPLIES = {
    "price-first": lambda f: True,
    "small-bet-defend-wide": lambda f: (f["bet_share"] <= 0.4 and not f["river_raise"] and f["made_hand"] != "high card"
                                        and f["villain"] != "nit"),
    "big-bet-polar": lambda f: f["bet_share"] >= 0.9 and not f["river_raise"],
    "mdf-is-a-ceiling": lambda f: f["bluff_catcher"] and f["villain"] in REGULAR,
    "mdf-needs-a-bluffer": lambda f: f["bluff_catcher"] and f["villain"] in PASSIVE,
    "mdf-does-not-pick-hands": lambda f: f["bluff_catcher"] and f["villain"] in REGULAR,
    "nit-bets-river": lambda f: f["villain"] == "nit" and f["bluff_catcher"] and not f["river_raise"],
    "nit-raises-river": lambda f: f["villain"] == "nit" and f["river_raise"] and f["made_hand"] not in BIG_HANDS,
    "station-bets-mean-it": lambda f: f["villain"] == "station" and f["bluff_catcher"],
    "station-no-bluffs": lambda f: f["villain"] == "station",
    "maniac-call-down": lambda f: (f["villain"] == "maniac" and not f["river_raise"] and f["made_hand"] != "high card"
                                   and not f["weak_bluff_catcher"] and not _scary(f)),
    "maniac-weak-catchers": lambda f: f["villain"] == "maniac" and f["weak_bluff_catcher"],
    "regular-back-to-math": lambda f: f["villain"] in REGULAR,
    "unknown-default-fold-big": lambda f: False,     # every benchmark spot has a known opponent type
    "pool-overfolds-rivers": lambda f: False,
    "passive-stays-passive": lambda f: f["villain"] in PASSIVE,
    "river-raise-is-value": lambda f: f["river_raise"] and f["bluff_catcher"] and f["villain"] != "maniac",
    "triple-barrel-is-strong": lambda f: (f["triple_barrel"] and f["weak_bluff_catcher"] and f["villain"] != "maniac"
                                          and not f["river_raise"]),
    "checked-turn-then-bets": lambda f: (f["villain_checked_turn"] and not f["river_raise"] and f["bluff_catcher"]
                                         and not f["weak_bluff_catcher"] and f["villain"] not in PASSIVE),
    "three-bet-pot-barrels": lambda f: f["villain_3bet_preflop"],
    "donk-leads-not-weak": lambda f: False,
    "strong-hands-call": lambda f: (f["strong_hand"] and not _scary(f) and f["bet_share"] <= 1.1
                                    and not (f["river_raise"] and f["villain"] in PASSIVE)),
    "counterfeit-two-pair": lambda f: f["counterfeit_two_pair"],
    "four-card-boards": lambda f: _scary(f) and f["made_hand"] in ("high card", "pair", "two pair", "trips") and f["villain"] != "maniac",
    "top-pair-vs-weak-pair": lambda f: bool(f["pair_kind"]),
    "unblock-the-bluffs": lambda f: f["three_flush"] and f["bluff_catcher"],
    "nut-blocker": lambda f: f["nut_flush_blocker"],
    "reads-beat-blockers": lambda f: f["three_flush"] and f["bluff_catcher"] and f["villain"] not in REGULAR,
    "frequency-and-size": lambda f: not f["river_raise"] and (f["bet_share"] >= 0.9 or f["bet_share"] <= 0.4),
    "value-bet-thin": lambda f: False,
    "close-spots-are-cheap": lambda f: f["villain"] in REGULAR and f["bluff_catcher"] and 0.4 < f["bet_share"] < 0.9,
    "gto-is-the-baseline": lambda f: f["villain"] in REGULAR,
}


@functools.cache
def load_library(path: Path = LIBRARY) -> list[dict]:
    return json.loads(Path(path).read_text())["cards"]


@functools.cache
def load_measured(path: Path = MEASURED) -> dict:
    return json.loads(Path(path).read_text())["cards"] if Path(path).exists() else {}


def applicable(spot: dict, cards: list[dict]) -> list[dict]:
    f = facts(spot)
    return [c for c in cards if APPLIES[c["id"]](f)]


def measure(spots: list[dict], cards: list[dict]) -> dict:
    """For every card: how often it applies. For cards that say call or fold: how often that was right,
    and what following it cost against always making the best decision."""
    out = {}
    all_facts = [facts(s) for s in spots]
    for c in cards:
        hit = [s for s, f in zip(spots, all_facts, strict=True) if APPLIES[c["id"]](f)]
        row: dict = {"applies": len(hit), "share": round(len(hit) / max(len(spots), 1), 4)}
        if c["advice"] and hit:
            right = sum(s["best"] == c["advice"] for s in hit)
            lost = sum(max(s["ev_call_bb"], 0.0) - (s["ev_call_bb"] if c["advice"] == "call" else 0.0) for s in hit)
            row |= {"right": round(right / len(hit), 4), "bb_lost_per_use": round(lost / len(hit), 3),
                    "by_villain": {}}
            for v in sorted({s["villain"] for s in hit}):
                sub = [s for s in hit if s["villain"] == v]
                row["by_villain"][v] = {"applies": len(sub), "right": round(sum(s["best"] == c["advice"] for s in sub) / len(sub), 4)}
        out[c["id"]] = row
    return out


def track(card: dict, measured: dict, villain: str, min_uses: int = 30) -> dict | None:
    """The card's record against this opponent type if there are enough practice spots, else overall.
    A rule can be right against one kind of player and wrong against another; the record says which."""
    m = measured.get(card["id"], {})
    v = m.get("by_villain", {}).get(villain)
    if v and v["applies"] >= min_uses:
        return v | {"scope": "against this opponent type"}
    if "right" in m and m["applies"] >= min_uses:
        return {"applies": m["applies"], "right": m["right"], "scope": "across all opponent types"}
    return None


def record(card: dict, measured: dict, villain: str) -> str:
    t = track(card, measured, villain)
    return f"right {t['right']:.0%} of the time in {t['applies']:,} practice spots {t['scope']}" if t else ""


_INDEX = None


def _index(cards: list[dict]):
    """BM25 over the cards' text, from rag-eval-engine."""
    global _INDEX
    if _INDEX is None:
        try:
            from rageval.bm25 import BM25Index
            from rageval.chunking import Chunk
        except ImportError as e:  # pragma: no cover - message for a missing optional install
            raise RuntimeError('text search needs rag-eval-engine: pip install -e ".[rag]"') from e
        _INDEX = BM25Index()
        _INDEX.add([Chunk(id=c["id"], doc_id=c["id"], text=" ".join((c["title"], c["rule"], c["why"]))) for c in cards])
    return _INDEX


def retrieve(spot: dict, cards: list[dict], measured: dict, k: int = 3, min_right: float = 0.6) -> list[dict]:
    """The k cards to show for this spot: measured instructions first (most reliable first), then the
    best-matching explanations by text search. Instructions with a poor or thin record are left out."""
    fits = applicable(spot, cards)
    v = spot["villain"]
    proven = [c for c in fits if c["advice"] and (track(c, measured, v) or {"right": 0})["right"] >= min_right]
    proven.sort(key=lambda c: -track(c, measured, v)["right"])
    picked = proven[:k]
    if len(picked) < k:
        explain = {c["id"]: c for c in fits if not c["advice"] and c["id"] != "price-first"}
        ranked = [h.chunk.id for h in _index(cards).search(describe(spot), k=len(cards)) if h.chunk.id in explain]
        ranked += [i for i in explain if i not in ranked]
        picked += [explain[i] for i in ranked[:k - len(picked)]]
    return picked


def coach_notes(spot: dict, cards: list[dict], measured: dict, k: int = 3) -> list[str]:
    notes = []
    for c in retrieve(spot, cards, measured, k):
        rec = record(c, measured, spot["villain"])
        tail = f" (Suggests: {c['advice']}; {rec}.)" if rec else ""
        notes.append(f"- {c['title']}. {c['rule']}{tail}")
    return notes


def rules_player(spot: dict, cards: list[dict], measured: dict) -> tuple[str, str]:
    """Follow the most reliable instruction that applies; with none, call only if the hand beats a
    random hand often enough for the price. Returns (action, the card id that decided or 'price')."""
    top = [c for c in retrieve(spot, cards, measured, k=1) if c["advice"]]
    if top:
        return top[0]["advice"], top[0]["id"]
    return ("call" if spot["equity_vs_random"] > spot["need_equity"] else "fold"), "price"


def _train(pattern: str, test: list[dict]) -> list[dict]:
    sys.path.insert(0, str(ROOT / "train"))
    from data import load

    spots, counts = load([Path(p) for p in glob.glob(pattern)], test)
    print("practice spots:", counts, file=sys.stderr)
    return spots


def main(argv: list[str] | None = None) -> None:
    from . import bench

    ap = argparse.ArgumentParser(prog="handreview-heuristics", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure", help="check every instruction against practice spots and save the record")
    m.add_argument("--train", required=True)
    p = sub.add_parser("player", help="score 'just follow the library' on the 200 test spots")
    p.add_argument("--out", default=str(bench.RESULTS / "heuristics-only.json"))
    s = sub.add_parser("show", help="the notes a model would be shown for one test spot")
    s.add_argument("spot")
    args = ap.parse_args(argv)
    cards, test = load_library(), bench.load_spots()

    if args.cmd == "measure":
        train = _train(args.train, test)
        got = measure(train, cards)
        MEASURED.write_text(json.dumps({"practice_spots": len(train), "cards": got}, indent=1) + "\n")
        for c in cards:
            if c["advice"]:
                r = got[c["id"]]
                per = "  ".join(f"{v} {x['right']:.0%} ({x['applies']})" for v, x in r.get("by_villain", {}).items())
                print(f"{c['id']:26} {c['advice']:5} applies {r['share']:6.1%}  right {r.get('right', 0):6.1%}  | {per}")
    elif args.cmd == "player":
        measured = load_measured()
        picks = [rules_player(s, cards, measured) for s in test]
        summary = bench.summarize(test, [1.0 if a == "call" else 0.0 for a, _ in picks])
        summary |= {"no_answer": 0, "median_seconds": 0.0}
        used: dict[str, int] = {}
        for _, why in picks:
            used[why] = used.get(why, 0) + 1
        out = {"model": "heuristics library only", "note": "no model: follows the most reliable rule that applies",
               "decided_by": used, "conditions": {"read": summary}}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps({k: summary[k] for k in ("accuracy", "ev_loss_bb", "ev_loss_ci95", "call_rate")} | {"decided_by": used}, indent=1))
    else:
        spot = next(x for x in test if x["id"] == args.spot)
        print(describe(spot), "\n")
        print("\n".join(coach_notes(spot, cards, load_measured())))
        print(f"\nbest: {spot['best']} (EV of calling {spot['ev_call_bb']} bb)")


if __name__ == "__main__":
    main()
