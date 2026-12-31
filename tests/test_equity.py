import itertools
import random

import pytest

from handreview.equity import DECK, category, describe, equity, evaluate7


@pytest.mark.parametrize("cards,cat", [
    ("Ah Kh Qh Jh Th 2c 3d", "straight flush"),
    ("5d 4d 3d 2d Ad Kc Kh", "straight flush"),  # steel wheel
    ("9s 9h 9d 9c 2h 3h 4h", "four of a kind"),
    ("Ks Kh Kd 2c 2h 7s 8d", "full house"),
    ("Ks Kh Kd 2c 2h 2s 8d", "full house"),  # two trips
    ("Ah 9h 7h 4h 2h Kc Qd", "flush"),
    ("Ac 2d 3h 4s 5c Kd Qh", "straight"),  # wheel
    ("Tc Jd Qh Ks Ac 2d 3h", "straight"),
    ("7c 7d 7h Ks 2c 4d 9h", "three of a kind"),
    ("7c 7d 9h 9s 2c 2d Kh", "two pair"),
    ("Ac Ad 9h 8s 2c 4d 6h", "one pair"),
    ("Ac Jd 9h 8s 2c 4d 6h", "high card"),
])
def test_categories(cards, cat):
    assert category(cards.split()) == cat


def test_ordering_and_kickers():
    ev = lambda s: evaluate7(s.split())
    assert ev("Ah Ad Kc 7s 4d 3c 2h") > ev("Ah Ad Qc 7s 4d 3c 2h")  # kicker
    assert ev("7c 7d 9h 9s Ac 2d 3h") > ev("7c 7d 9h 9s Kc 2d 3h")  # two-pair kicker
    assert ev("6c 7d 8h 9s Tc 2d 3h") > ev("Ac 2d 3h 4s 5c Kd Qh")  # 10-high > wheel
    assert ev("Ks Kh Kd Ac Ah 2c 3d") > ev("Qs Qh Qd Ac Ah Kc 3d")


def test_matches_best_of_five_brute_force():
    rng = random.Random(1)
    for _ in range(300):
        cards = rng.sample(DECK, 7)
        best = max(evaluate7(list(c)) for c in itertools.combinations(cards, 5))
        assert evaluate7(cards) == best


def test_equity_sanity():
    assert equity(["Ah", "Ad"], [], iters=4000) == pytest.approx(0.85, abs=0.02)  # AA vs random
    assert equity(["7c", "2d"], [], iters=4000) == pytest.approx(0.35, abs=0.03)
    nuts = equity(["Ah", "Kh"], ["Qh", "Jh", "Th", "2c", "3d"])
    assert nuts == 1.0
    assert describe(["Ah", "Kd"], ["Ks", "7d", "2c"]) == "one pair (Ks)"


def test_draws():
    assert describe(["7s", "6s"], ["8s", "5d", "2s"]) == "high card + flush draw + open-ended straight draw"
    assert describe(["Ah", "Kd"], ["Qs", "Jd", "2c"]) == "high card + gutshot straight draw"
    assert describe(["7s", "6s"], ["8s", "5d", "2s", "Kh", "4c"]) == "straight (8-high)"


def _reference_equity(hero, board, iters=3000, seed=0):
    """The straightforward algorithm: score both hands as strings for every villain hand x
    runout (turn and river), or for every seeded deal (earlier). `equity` must match it exactly."""
    dead = set(hero) | set(board)
    deck = [c for c in DECK if c not in dead]
    need = 5 - len(board)
    win = total = 0.0
    if need <= 1:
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


# boards where only one suit can flush, where it already has, and where none can
FLUSH_SPOTS = [
    (["Ah", "2c"], ["Kh", "Qh", "Jh", "Th", "9h"]),  # five hearts on board: board plays
    (["2h", "3c"], ["Kh", "Qh", "7h", "4h", "9s"]),  # four hearts: any heart beats hero's
    (["Ah", "Kd"], ["Qh", "7h", "2h", "9c", "9d"]),  # three hearts on a paired board
    (["Ts", "9s"], ["8s", "7s", "2d", "Kh"]),  # turn: open-ended straight flush draw
    (["Ac", "Ad"], ["Kh", "Qs", "7d", "2c", "5h"]),  # rainbow: nobody can flush
    (["7c", "7d"], ["7h", "7s", "Kc", "Kd"]),  # quads on the turn
]


@pytest.mark.parametrize("hero,board", FLUSH_SPOTS)
def test_exact_equity_on_flush_boards_matches_brute_force(hero, board):
    assert equity(hero, board) == _reference_equity(hero, board)


def test_exact_equity_matches_brute_force_on_random_spots():
    rng = random.Random(7)
    for i in range(30):
        cards = rng.sample(DECK, 7 if i < 24 else 6)  # 24 rivers, 6 turns
        hero, board = cards[:2], cards[2:]
        assert equity(hero, board) == _reference_equity(hero, board), (hero, board)


def test_seeded_monte_carlo_is_unchanged():
    rng = random.Random(8)
    for n_board in (0, 0, 3, 3):
        cards = rng.sample(DECK, 2 + n_board)
        hero, board = cards[:2], cards[2:]
        for seed in (0, 5):
            assert equity(hero, board, iters=500, seed=seed) == \
                _reference_equity(hero, board, iters=500, seed=seed)


def test_lowercase_cards_still_parse():
    assert evaluate7(["ah", "KH", "qh", "jh", "th", "2c", "3d"]) == \
        evaluate7(["Ah", "Kh", "Qh", "Jh", "Th", "2c", "3d"])
