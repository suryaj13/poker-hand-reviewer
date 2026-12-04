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
