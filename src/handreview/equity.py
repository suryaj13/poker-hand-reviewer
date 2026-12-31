"""Hand evaluation + equity, so reviewers get real numbers instead of guessing.

`evaluate7` scores any 5-7 card hand as a comparable int. `equity` estimates hero's share of the
pot against N uniformly random hands: exact enumeration when the river or turn is out,
seeded Monte Carlo before that (the browser app runs the same algorithm, see docs/engine.js).

Omaha (`game="omaha"`, 4 hole cards): a hand is exactly two hole cards plus exactly three
board cards, so `evaluate_omaha` takes the best of the 6 x 10 such five-card hands, and four
hearts in hand with one on board is not a flush. Omaha equity is always seeded Monte Carlo:
exact enumeration on the river would be C(45, 4) = 148,995 villain hands, each 60 evaluations.
"""

from __future__ import annotations

import itertools
import random

RANKS = "23456789TJQKA"
SUITS = "cdhs"
CATEGORIES = ["high card", "one pair", "two pair", "three of a kind", "straight", "flush",
              "full house", "four of a kind", "straight flush"]
DECK = [r + s for r in RANKS for s in SUITS]


def card(c: str) -> tuple[int, int]:
    return RANKS.index(c[0].upper()), SUITS.index(c[1].lower())


def _straight_high(mask: int) -> int:
    """Highest rank of a 5-long run in a 13-bit rank mask (wheel A-5 counts as 5-high), else -1."""
    bits = (mask << 1) | ((mask >> 12) & 1)  # rank r -> bit r+1, and the ace again at bit 0
    for hi in range(12, 2, -1):
        if (bits >> (hi - 3)) & 0b11111 == 0b11111:
            return hi
    return -1


def evaluate7(cards: list[str]) -> int:
    rs = [card(c) for c in cards]
    counts = [0] * 13
    suits: list[list[int]] = [[] for _ in range(4)]
    for r, s in rs:
        counts[r] += 1
        suits[s].append(r)

    def score(cat: int, kick: list[int]) -> int:
        v = cat
        for k in (kick + [0] * 5)[:5]:
            v = v * 16 + k
        return v

    for s in suits:
        if len(s) >= 5:
            mask = sum(1 << r for r in s)
            hi = _straight_high(mask)
            if hi >= 0:
                return score(8, [hi])
    by_count = sorted(((counts[r], r) for r in range(13) if counts[r]), reverse=True)
    if by_count[0][0] == 4:
        quad = by_count[0][1]
        return score(7, [quad, max(r for r in range(13) if counts[r] and r != quad)])
    trips = [r for c, r in by_count if c == 3]
    pairs = [r for c, r in by_count if c == 2]
    if trips and (len(trips) > 1 or pairs):
        t = trips[0]
        p = max(trips[1:] + pairs)
        return score(6, [t, p])
    for s in suits:
        if len(s) >= 5:
            return score(5, sorted(s, reverse=True)[:5])
    hi = _straight_high(sum(1 << r for r in range(13) if counts[r]))
    if hi >= 0:
        return score(4, [hi])
    singles = sorted((r for r in range(13) if counts[r] == 1), reverse=True)
    if trips:
        return score(3, [trips[0]] + singles[:2])
    if len(pairs) >= 2:
        rest = sorted([r for r in range(13) if counts[r] and r not in pairs[:2]], reverse=True)
        return score(2, pairs[:2] + rest[:1])
    if pairs:
        return score(1, [pairs[0]] + singles[:3])
    return score(0, singles[:5])


# Five-card lookup tables for Omaha, which scores 60 five-card hands per player per deal.
# A five-card hand's value depends only on its ranks and on whether all five share a suit,
# so every value `evaluate7` can give a five-card hand is precomputed once, keyed by the
# sorted rank tuple: 6,175 rank multisets that aren't flushes, 1,287 that can be. Same ints as
# `evaluate7`, so Omaha and hold'em scores stay comparable.
_PLAIN: dict[tuple[int, ...], int] = {}
_FLUSH: dict[tuple[int, ...], int] = {}


def _build_tables() -> None:
    for ranks in itertools.combinations_with_replacement(range(13), 5):
        if max(ranks.count(r) for r in ranks) > 4:
            continue
        seen: dict[int, int] = {}
        suits = []
        for r in ranks:  # same-rank cards get different suits
            suits.append(seen.get(r, 0))
            seen[r] = suits[-1] + 1
        if len(set(suits)) == 1:  # five distinct ranks, all suit 0: break the flush
            suits[0] = 1
        cards = [RANKS[r] + SUITS[s] for r, s in zip(ranks, suits)]
        _PLAIN[ranks] = evaluate7(cards)
        if len(set(ranks)) == 5:
            _FLUSH[ranks] = evaluate7([RANKS[r] + "h" for r in ranks])


def _omaha_best(hole: list[tuple[int, int]], board: list[tuple[int, int]]) -> int:
    if not _PLAIN:
        _build_tables()
    plain, flush = _PLAIN, _FLUSH
    pairs = [(r1, r2, s1 if s1 == s2 else -1)
             for (r1, s1), (r2, s2) in itertools.combinations(hole, 2)]
    triples = [(a, b, c, sa if sa == sb == sc else -2)
               for (a, sa), (b, sb), (c, sc) in itertools.combinations(board, 3)]
    best = 0
    for r1, r2, sp in pairs:
        for a, b, c, st in triples:
            key = tuple(sorted((r1, r2, a, b, c)))
            v = flush[key] if sp == st else plain[key]
            best = max(best, v)
    return best


def evaluate_omaha(hole: list[str], board: list[str]) -> int:
    """Best Omaha hand: exactly 2 of `hole` with exactly 3 of `board` (3 to 5 board cards).

    Equal to the max of `evaluate7` over every 2-hole + 3-board hand (tests check it), read
    from the five-card tables instead of evaluated 60 times.
    """
    if len(board) < 3:
        raise ValueError(f"an Omaha hand needs at least 3 board cards, got {len(board)}")
    return _omaha_best([card(c) for c in hole], [card(c) for c in board])


def evaluate(hole: list[str], board: list[str], game: str = "holdem") -> int:
    """Strength of hero's best hand under `game`'s hole-card rule."""
    if game == "omaha":
        return evaluate_omaha(hole, board)
    if game != "holdem":
        raise ValueError(f"unknown game {game!r}")
    return evaluate7(hole + board)


def category(cards: list[str]) -> str:
    return CATEGORIES[evaluate7(cards) >> 20]


def describe(hole: list[str], board: list[str], game: str = "holdem") -> str:
    """Made hand in plain words, e.g. 'one pair (K)' or 'flush draw' style hints left to the LLM."""
    if game == "omaha":
        return _describe_omaha(hole, board)
    if not board:
        hi, lo = sorted((card(c)[0] for c in hole), reverse=True)
        suited = card(hole[0])[1] == card(hole[1])[1]
        kind = "pocket pair" if hi == lo else ("suited" if suited else "offsuit")
        return f"{RANKS[hi]}{RANKS[lo]} {kind}"
    extra = draws(hole, board)
    made = _made(hole, board)
    return made + (" + " + " + ".join(extra) if extra else "")


def _made(hole: list[str], board: list[str], game: str = "holdem") -> str:
    v = evaluate(hole, board, game)
    cat = v >> 20
    top = (v >> 16) & 0xF
    if cat in (1, 3, 7):
        return f"{CATEGORIES[cat]} ({RANKS[top]}s)"
    if cat == 2:
        return f"two pair ({RANKS[top]}s and {RANKS[(v >> 12) & 0xF]}s)"
    if cat in (4, 8):
        return f"{CATEGORIES[cat]} ({RANKS[top]}-high)"
    return CATEGORIES[cat]


def draws(hole: list[str], board: list[str]) -> list[str]:
    """Flush draws and straight draws that need one more card (only before the river)."""
    if not board or len(board) >= 5:
        return []
    cards = [card(c) for c in hole + board]
    out = []
    for s_ in range(4):
        n = sum(1 for _, s in cards if s == s_)
        if n == 4 and any(card(c)[1] == s_ for c in hole):
            out.append("flush draw")
    mask = sum(1 << r for r, _ in {c for c in cards})
    if _straight_high(mask) < 0:
        completing = [r for r in range(13) if not mask >> r & 1 and _straight_high(mask | 1 << r) >= 0]
        if len(completing) >= 2:
            out.append("open-ended straight draw")
        elif completing:
            out.append("gutshot straight draw")
    return out


def _describe_omaha(hole: list[str], board: list[str]) -> str:
    if not board:
        ranks = sorted((card(c)[0] for c in hole), reverse=True)
        per_suit = sorted((sum(card(c)[1] == s for c in hole) for s in range(4)), reverse=True)
        suits = {(2, 2): "double-suited", (2, 1): "single-suited", (3, 1): "single-suited",
                 (4, 0): "one suit", (1, 1): "rainbow"}[tuple(per_suit[:2])]
        pairs = [RANKS[r] for r in set(ranks) if ranks.count(r) >= 2]
        shape = f", paired ({', '.join(sorted(pairs, key=RANKS.index, reverse=True))})" if pairs else ""
        return "".join(RANKS[r] for r in ranks) + f" {suits}{shape}"
    extra = omaha_draws(hole, board)
    made = _made(hole, board, "omaha")
    return made + (" + " + " + ".join(extra) if extra else "")


def _omaha_straight(hole_ranks: list[int], board_ranks: list[int]) -> bool:
    """Can 2 of the hole ranks and 3 of the board ranks make five in a row?"""
    for h in itertools.combinations(hole_ranks, 2):
        for b in itertools.combinations(board_ranks, 3):
            ranks = set(h + b)
            if len(ranks) == 5 and _straight_high(sum(1 << r for r in ranks)) >= 0:
                return True
    return False


def omaha_draws(hole: list[str], board: list[str]) -> list[str]:
    """Omaha draws that need one more board card, counting only two-hole-card hands.

    Flush draw: two board cards of a suit and at least two of it in hand. Straight draws are
    named by how many ranks would complete one: 1 gutshot, 2 open-ended, 3+ a wrap.
    """
    if not board or len(board) >= 5:
        return []
    hc, bc = [card(c) for c in hole], [card(c) for c in board]
    out = []
    for s_ in range(4):
        on_board = sum(1 for _, s in bc if s == s_)
        if on_board == 2 and sum(1 for _, s in hc if s == s_) >= 2:
            out.append("flush draw")
    hr, br = [r for r, _ in hc], [r for r, _ in bc]
    if not _omaha_straight(hr, br):
        completing = sum(_omaha_straight(hr, br + [r]) for r in range(13))
        if completing >= 3:
            out.append("wrap straight draw")
        elif completing == 2:
            out.append("open-ended straight draw")
        elif completing:
            out.append("gutshot straight draw")
    return out


def equity(hero: list[str], board: list[str], iters: int = 3000, seed: int = 0,
           game: str = "holdem") -> float:
    """Hero's expected pot share vs one uniformly random hand (ties split).

    Omaha: the villain gets 4 random cards, both hands play exactly two hole cards, and the
    estimate is always seeded Monte Carlo over `iters` deals.
    """
    if game == "omaha":
        return _equity_omaha(hero, board, iters, seed)
    dead = set(hero) | set(board)
    deck = [c for c in DECK if c not in dead]
    need = 5 - len(board)
    win = total = 0.0
    if need <= 1:  # exact: every villain hand x every runout
        for v in itertools.combinations(deck, 2):
            rest = [c for c in deck if c not in v]
            for run in itertools.combinations(rest, need):
                b = board + list(run)
                h, w = evaluate7(hero + b), evaluate7(list(v) + b)
                win += 1.0 if h > w else 0.5 if h == w else 0.0
                total += 1
        return win / total
    rng = random.Random(seed)
    for _ in range(iters):
        draw = rng.sample(deck, 2 + need)
        b = board + draw[2:]
        h, w = evaluate7(hero + b), evaluate7(draw[:2] + b)
        win += 1.0 if h > w else 0.5 if h == w else 0.0
        total += 1
    return win / total


def _equity_omaha(hero: list[str], board: list[str], iters: int, seed: int) -> float:
    if len(hero) != 4:
        raise ValueError(f"Omaha hero needs 4 hole cards, got {len(hero)}")
    dead = set(hero) | set(board)
    deck = [c for c in DECK if c not in dead]
    need = 5 - len(board)
    rng = random.Random(seed)
    parsed = {c: card(c) for c in deck + hero + board}
    hero_c, board_c = [parsed[c] for c in hero], [parsed[c] for c in board]
    win = 0.0
    for _ in range(iters):
        draw = rng.sample(deck, 4 + need)  # same deals, in the same order, as evaluating strings
        b = board_c + [parsed[c] for c in draw[4:]]
        h, w = _omaha_best(hero_c, b), _omaha_best([parsed[c] for c in draw[:4]], b)
        win += 1.0 if h > w else 0.5 if h == w else 0.0
    return win / iters
