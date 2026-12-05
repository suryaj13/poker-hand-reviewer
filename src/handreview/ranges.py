"""Villain ranges: parse range notation, infer a range from villain's actions, equity vs it.

Equity vs a random hand overstates hero badly once villain has shown strength (a 3-bet, a
river bet). This module narrows villain's holdings the way a human reviewer would:

1. preflop: map villain's last voluntary action (open, call, 3-bet, ...) to a preset range;
2. postflop: every time villain bets, raises or calls, drop combos that miss the board
   entirely (no improvement over the board and no draw).

The presets are coarse, hand-written 6-max-style ranges, not solver output, and the postflop
filter models no bluffs. That is deliberate: the goal is a better anchor than "random hand",
stated plainly in the prompt so the reviewer knows what the number assumes.
"""

from __future__ import annotations

import itertools
import random
import re
from dataclasses import dataclass, field

from .equity import DECK, RANKS, SUITS, draws, evaluate7
from .parser import STREETS, Hand

Combo = tuple[str, str]

PRESETS = {
    "any two": "",  # empty spec = every combo
    "open-raise": "22+, A2s+, K9s+, Q9s+, J9s+, T9s, 98s, 87s, 76s, 65s, ATo+, KTo+, QTo+, JTo",
    "call vs raise": "22-JJ, A2s-AQs, K9s+, Q9s+, J9s+, T8s+, 97s+, 86s+, 75s+, 65s, 54s, "
                     "ATo-AQo, KJo+, QJo",
    "3-bet": "TT+, AQs+, AKo, A5s-A4s",
    "call vs 3-bet": "77-QQ, AJs-AKs, KQs, AQo-AKo",
    "4-bet+": "QQ+, AKs, AKo",
}

_CARD = "[2-9TJQKA][cdhs]"
_SPECIFIC = re.compile(rf"^({_CARD})({_CARD})$")
_HAND = re.compile(r"^([2-9TJQKA])([2-9TJQKA])([so]?)$")


class RangeError(ValueError):
    pass


def _combos(hi: int, lo: int, kind: str) -> list[Combo]:
    """All suit combos for one hand class, e.g. (A, K, 's') -> AcKc AdKd AhKh AsKs."""
    if hi == lo:
        return [(RANKS[hi] + a, RANKS[hi] + b) for a, b in itertools.combinations(SUITS, 2)]
    out = []
    for a in SUITS:
        for b in SUITS:
            if (kind == "s" and a != b) or (kind == "o" and a == b):
                continue
            out.append((RANKS[hi] + a, RANKS[lo] + b))
    return out


def _canonical(combos) -> list[Combo]:
    """Higher card first inside each combo, combos in a stable sorted order."""
    return sorted(tuple(sorted(c, key=DECK.index, reverse=True)) for c in combos)


def _hand_class(tok: str) -> tuple[int, int, str]:
    m = _HAND.match(tok)
    if not m:
        raise RangeError(f"can't parse hand {tok!r}")
    hi, lo, kind = RANKS.index(m[1]), RANKS.index(m[2]), m[3]
    if hi < lo:
        hi, lo = lo, hi
    if hi == lo and kind:
        raise RangeError(f"pair {tok!r} can't be suited or offsuit")
    return hi, lo, kind


def parse_range(spec: str) -> list[Combo]:
    """Parse standard range notation into concrete two-card combos.

    Supports pairs (``77``, ``77+``, ``22-55``), suited/offsuit/both (``AKs``, ``AKo``, ``AK``),
    kicker runs (``ATs+``, ``K9s-K6s``) and specific combos (``AhKh``). An empty spec means
    every one of the 1326 starting hands. Raises RangeError on anything else.
    """
    if not spec.strip():
        return _canonical(itertools.combinations(DECK, 2))
    found: set[frozenset[str]] = set()
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            raise RangeError(f"empty token in {spec!r}")
        if m := _SPECIFIC.match(tok):
            if m[1] == m[2]:
                raise RangeError(f"combo {tok!r} repeats a card")
            found.add(frozenset((m[1], m[2])))
            continue
        classes: list[tuple[int, int, str]]
        if "-" in tok:
            a, b = (_hand_class(t.strip()) for t in tok.split("-", 1))
            if a[2] != b[2] or (a[0] == a[1]) != (b[0] == b[1]):
                raise RangeError(f"range {tok!r} mixes hand shapes")
            if a[0] == a[1]:  # 22-55
                lo, hi = sorted((a[0], b[0]))
                classes = [(r, r, "") for r in range(lo, hi + 1)]
            else:  # K9s-K6s
                if a[0] != b[0]:
                    raise RangeError(f"range {tok!r} must keep the same top card")
                lo, hi = sorted((a[1], b[1]))
                classes = [(a[0], k, a[2]) for k in range(lo, hi + 1)]
        elif tok.endswith("+"):
            hi, lo, kind = _hand_class(tok[:-1])
            if hi == lo:  # 77+ -> 77..AA
                classes = [(r, r, "") for r in range(lo, 13)]
            else:  # ATs+ -> ATs..AKs
                classes = [(hi, k, kind) for k in range(lo, hi)]
        else:
            classes = [_hand_class(tok)]
        for hi, lo, kind in classes:
            found.update(frozenset(c) for c in _combos(hi, lo, kind))
    return _canonical(found)


@dataclass
class VillainRange:
    villain: str
    combos: list[Combo]
    steps: list[str] = field(default_factory=list)  # how we got here, for the prompt

    def label(self) -> str:
        return ", then ".join(self.steps)


def _villain(hand: Hand) -> str | None:
    """The opponent hero is up against: never folded, most chips put in voluntarily."""
    folded = {a.player for acts in hand.actions.values() for a in acts if a.verb == "folds"}
    live = [p for p in hand.stacks if p != hand.hero and p not in folded]
    if not live:
        return None
    invested = {p: sum(a.amount for acts in hand.actions.values() for a in acts
                       if a.player == p and a.verb in ("bets", "raises", "calls")) for p in live}
    return max(live, key=lambda p: invested[p])


def _actions_before_decision(hand: Hand, street: str):
    """Actions on `street` up to hero's last decision there (later ones hero couldn't see)."""
    acts = hand.actions[street]
    hero_idx = [i for i, a in enumerate(acts) if a.player == hand.hero]
    return acts[: hero_idx[-1]] if hero_idx else acts


def _preflop_role(actions, villain: str) -> str:
    role, raises = "any two", 0
    for a in actions:
        if a.player == villain:
            if a.verb == "raises":
                role = ["open-raise", "3-bet"][raises] if raises < 2 else "4-bet+"
            elif a.verb == "calls":
                role = ["any two", "call vs raise"][raises] if raises < 2 else "call vs 3-bet"
        if a.verb == "raises":
            raises += 1
    return role


def _connects(combo: Combo, board: list[str]) -> bool:
    """Combo improves on the board alone, or holds a draw."""
    return (evaluate7(list(combo) + board) >> 20 > evaluate7(board) >> 20
            or bool(draws(list(combo), board)))


def infer_range(hand: Hand, street: str) -> VillainRange | None:
    """Villain's likely holdings at hero's decision point on `street`; None if no villain."""
    villain = _villain(hand)
    if villain is None:
        return None
    upto = STREETS.index(street)
    pre = hand.actions["preflop"] if upto > 0 else _actions_before_decision(hand, "preflop")
    role = _preflop_role(pre, villain)
    dead = set(hand.hero_cards) | set(hand.board_on(street))
    combos = [c for c in parse_range(PRESETS[role]) if not dead & set(c)]
    steps = [f"{role} preflop"]
    for s in STREETS[1: upto + 1]:
        acts = hand.actions[s] if s != street else _actions_before_decision(hand, s)
        verbs = [a.verb for a in acts if a.player == villain and a.verb in ("bets", "raises", "calls")]
        if not verbs:
            continue
        kept = [c for c in combos if _connects(c, hand.board_on(s))]
        if kept:  # never narrow to nothing; keep the wider range instead
            combos = kept
            steps.append(f"{verbs[-1].rstrip('s')} {s}")
    return VillainRange(villain, combos, steps)


def equity_vs_range(hero: list[str], board: list[str], combos: list[Combo],
                    iters: int = 3000, seed: int = 0) -> float:
    """Hero's pot share vs villain holding a uniformly weighted combo from `combos`.

    Exact (every combo x every runout) on the turn and river, seeded Monte Carlo earlier.
    Combos that collide with hero's cards or the board are dropped first.
    """
    dead = set(hero) | set(board)
    live = [c for c in combos if not dead & set(c)]
    if not live:
        raise RangeError("villain range is empty after removing hero's cards and the board")
    need = 5 - len(board)
    win = total = 0.0
    if need <= 1:
        deck = [c for c in DECK if c not in dead]
        for v in live:
            rest = [c for c in deck if c not in v]
            for run in itertools.combinations(rest, need):
                b = board + list(run)
                h, w = evaluate7(hero + b), evaluate7(list(v) + b)
                win += 1.0 if h > w else 0.5 if h == w else 0.0
                total += 1
        return win / total
    rng = random.Random(seed)
    for _ in range(iters):
        v = rng.choice(live)
        deck = [c for c in DECK if c not in dead and c not in v]
        b = board + rng.sample(deck, need)
        h, w = evaluate7(hero + b), evaluate7(list(v) + b)
        win += 1.0 if h > w else 0.5 if h == w else 0.0
        total += 1
    return win / total
