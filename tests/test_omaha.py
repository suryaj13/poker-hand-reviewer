"""4-card Omaha: exactly two hole cards play, so hold'em math gives wrong numbers."""

import itertools
import random

import pytest

from handreview.equity import (
    CATEGORIES,
    DECK,
    describe,
    equity,
    evaluate,
    evaluate7,
    evaluate_omaha,
    omaha_draws,
)
from handreview.graph import equity_line
from handreview.parser import ParseError, parse_hand

PLO = """PokerStars Hand #2001: Omaha Pot Limit ($0.25/$0.50 USD) - 2026/12/20 21:00:00 ET
Table 'Home' 6-max Seat #1 is the button
Seat 1: Hero ($50 in chips)
Seat 2: Villain ($62.40 in chips)
Hero: posts small blind $0.25
Villain: posts big blind $0.50
*** HOLE CARDS ***
Dealt to Hero [Jh Th 4c 3d]
Hero: raises $1 to $1.50
Villain: calls $1
*** FLOP *** [9h 8c 2h]
Villain: checks
Hero: bets $2
Villain: calls $2
*** TURN *** [9h 8c 2h] [Kd]
Villain: checks
Hero: checks
*** RIVER *** [9h 8c 2h Kd] [5h]
Villain: bets $4
Hero: calls $4
"""


def cat(v: int) -> str:
    return CATEGORIES[v >> 20]


def test_parses_an_omaha_hand():
    h = parse_hand(PLO)
    assert (h.game, h.game_name) == ("omaha", "Omaha Pot Limit")
    assert h.hero_cards == ["Jh", "Th", "4c", "3d"]
    assert h.board == ["9h", "8c", "2h", "Kd", "5h"]
    assert (h.small_blind, h.big_blind) == (0.25, 0.5)


def test_holdem_hands_are_unchanged():
    h = parse_hand(PLO.replace("Omaha Pot Limit", "Hold'em No Limit").replace(" 4c 3d", ""))
    assert (h.game, h.game_name, h.hero_cards) == ("holdem", "Hold'em No Limit", ["Jh", "Th"])
    bare = parse_hand(PLO.replace("Omaha Pot Limit ", "").replace(" 4c 3d", ""))
    assert bare.game == "holdem"  # no game named: hold'em, as before


@pytest.mark.parametrize("header", ["Omaha Hi/Lo Pot Limit", "5 Card Omaha Pot Limit",
                                    "7 Card Stud Limit", "Courchevel Pot Limit"])
def test_refuses_games_it_would_get_wrong(header):
    with pytest.raises(ParseError, match="unsupported game"):
        parse_hand(PLO.replace("Omaha Pot Limit", header))


def test_hole_card_count_must_match_the_game():
    with pytest.raises(ParseError, match="deals 4 hole cards"):
        parse_hand(PLO.replace("[Jh Th 4c 3d]", "[Jh Th]"))
    holdem = PLO.replace("Omaha Pot Limit", "Hold'em No Limit")
    with pytest.raises(ParseError, match="deals 2 hole cards"):
        parse_hand(holdem)


@pytest.mark.parametrize("hole,board,want", [
    # four hearts in hand and one on board: hold'em would call it a flush, Omaha can't
    ("Ah Kh Qh Jh", "Th 2c 3d 7s 8c", "high card"),
    # four to a flush on board and the ace in hand: hold'em has the nut flush, Omaha nothing
    ("Ah Kc 7d 2s", "Qh Jh 9h 5h 3c", "high card"),
    # board trips: hero must use two hole cards, so AA plays as a full house
    ("Ac Ad Qh Jh", "Ks Kh Kd 7c 2s", "full house"),
    # board straight flush, hero has nothing in spades: only a straight from the hole cards
    ("As 2c 3d 4h", "5s 6s 7s 8s 9c", "straight"),
    # quads on board are not hero's: best is K-K + three of the board
    ("Kc Kh 3d 4h", "9s 9h 9d 9c 2c", "full house"),
    ("Jh Th 4c 3d", "9h 8c 2h Kd 5h", "flush"),
])
def test_omaha_hands_use_exactly_two_hole_cards(hole, board, want):
    assert cat(evaluate_omaha(hole.split(), board.split())) == want


def test_omaha_never_beats_the_any_five_hand_and_matches_it_when_it_can():
    rng = random.Random(3)
    for _ in range(2000):
        cards = rng.sample(DECK, 9)
        hole, board = cards[:4], cards[4:]
        best_any = evaluate7(hole + board)
        v = evaluate_omaha(hole, board)
        assert v <= best_any
        # independent check: every 2+3 hand, scored as a plain 5-card hand
        want = max(evaluate7(list(h) + list(b)) for h in itertools.combinations(hole, 2)
                   for b in itertools.combinations(board, 3))
        assert v == want
    with pytest.raises(ValueError):
        evaluate_omaha(["Ah", "Kh", "Qh", "Jh"], ["2c", "3d"])
    with pytest.raises(ValueError, match="game"):
        evaluate(["Ah", "Kh"], ["2c", "3d", "4s"], game="stud")


def test_five_card_tables_match_evaluate7():
    import handreview.equity as eq

    eq._build_tables()
    assert (len(eq._PLAIN), len(eq._FLUSH)) == (6175, 1287)
    rng = random.Random(7)
    for _ in range(20_000):
        hand = rng.sample(DECK, 5)
        ranks = tuple(sorted(DECK.index(c) // 4 for c in hand))
        flush = len({c[1] for c in hand}) == 1
        assert (eq._FLUSH if flush else eq._PLAIN)[ranks] == evaluate7(hand)
    for ranks, v in eq._FLUSH.items():  # every flush entry, straight flushes included
        assert v == evaluate7([eq.RANKS[r] + "s" for r in ranks])


def test_omaha_equity():
    nuts = ["Ah", "Kh", "2c", "3d"]  # royal flush with two hole cards
    assert equity(nuts, ["Qh", "Jh", "Th", "2s", "7c"], iters=300, game="omaha") == 1.0
    a = equity(["As", "Ah", "Ks", "Kh"], [], iters=1500, seed=0, game="omaha")
    b = equity(["As", "Ah", "Ks", "Kh"], [], iters=1500, seed=1, game="omaha")
    assert a == equity(["As", "Ah", "Ks", "Kh"], [], iters=1500, seed=0, game="omaha")  # seeded
    assert abs(a - b) < 0.05
    # the best preflop PLO hand is far from the 85% AA gets in hold'em
    assert 0.62 < a < 0.80
    trash = equity(["7c", "2d", "8h", "3s"], [], iters=1500, game="omaha")
    assert trash < 0.45 < a
    with pytest.raises(ValueError):
        equity(["Ah", "Kh"], [], game="omaha")


def test_omaha_descriptions_and_draws():
    assert describe(["As", "Ah", "Ks", "Kh"], [], "omaha") == "AAKK double-suited, paired (A, K)"
    assert describe(["Jh", "Th", "9c", "8d"], [], "omaha") == "JT98 single-suited"
    assert describe(["Jh", "Tc", "9d", "2s"], [], "omaha") == "JT92 rainbow"
    # two hearts in hand + two on board: flush draw; JT with 9-8 on board: open-ended
    assert describe(["Jh", "Th", "4c", "3d"], ["9h", "8c", "2h"], "omaha") == \
        "high card + flush draw + open-ended straight draw"
    # one heart in hand is no Omaha flush draw, whatever the board has
    assert "flush draw" not in omaha_draws(["Jh", "Tc", "4c", "3d"], ["9h", "8h", "2h"])
    # a wrap: 9-8-6-5 on 7-4-K, any 3, 5, 6 or 8 makes a straight
    assert "wrap straight draw" in omaha_draws(["9c", "8d", "6h", "5s"], ["7c", "4d", "Kh"])
    # one connecting board card is no draw at all in Omaha (three board cards must play)
    assert omaha_draws(["9c", "8d", "6h", "5s"], ["7c", "2d", "Kh"]) == []
    assert omaha_draws(["Ac", "Kd", "6h", "5s"], ["Qc", "Jd", "2h"]) == ["gutshot straight draw"]
    assert omaha_draws(["9c", "8d", "6h", "5s"], ["7c", "2d", "Kh", "Ah", "3s"]) == []


def test_review_prompt_uses_omaha_numbers():
    h = parse_hand(PLO)
    line = equity_line(h, "river")
    assert "flush" in line and "exactly two hole cards" in line
    assert "equity vs a random hand" in line
    holdem = parse_hand(PLO.replace("Omaha Pot Limit", "Hold'em No Limit").replace(" 4c 3d", ""))
    assert "exactly two" not in equity_line(holdem, "river")
