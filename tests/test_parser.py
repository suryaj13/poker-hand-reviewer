from pathlib import Path

import pytest

from handreview.parser import ParseError, parse_hand

SAMPLE = (Path(__file__).parent.parent / "data" / "hands" / "sample_1.txt").read_text()


def test_parses_sample():
    h = parse_hand(SAMPLE)
    assert (h.id, h.small_blind, h.big_blind) == ("1001", 1.0, 2.0)
    assert h.hero == "Hero" and h.hero_cards == ["Ah", "Kd"]
    assert h.board == ["Ks", "7d", "2c", "9h", "Qs"]
    assert h.streets_played() == ["preflop", "flop", "turn", "river"]
    raise_ = h.actions["preflop"][2]
    assert (raise_.verb, raise_.amount) == ("raises", 6.0)
    assert h.board_on("turn") == ["Ks", "7d", "2c", "9h"]


def test_rejects_missing_header():
    with pytest.raises(ParseError):
        parse_hand("Seat 1: Hero ($100 in chips)")


def test_rejects_unseated_player():
    bad = SAMPLE.replace("Villain: calls 4", "Ghost: calls 4")
    with pytest.raises(ParseError):
        parse_hand(bad)


TOURNAMENT = """PokerStars Hand #250000000001: Tournament #3500000000, $10+$1 USD Hold'em No Limit - \
Level XII (1,000/2,000) - 2026/12/01 20:15:00 ET
Table '3500000000 12' 9-max Seat #4 is the button
Seat 1: Villain1 (45,210 in chips)
Seat 4: Hero (102,500 in chips)
Seat 6: Villain2 (30,000 in chips)
Villain1: posts the ante 250
Hero: posts the ante 250
Villain2: posts the ante 250
Villain2: posts small blind 1,000
Villain1: posts big blind 2,000
*** HOLE CARDS ***
Dealt to Hero [Ah Kh]
Hero: raises 2,000 to 4,000
Villain2: folds
Villain1: calls 2,000
*** FLOP *** [Kd 7c 2h]
Villain1: checks
Hero: bets 5,500
Villain1: raises 12,000 to 17,500
Hero: raises 23,710 to 41,210
Villain1: calls 23,710 and is all-in
*** TURN *** [Kd 7c 2h] [3s]
*** RIVER *** [Kd 7c 2h 3s] [9d]
"""


def test_thousands_separators_in_a_tournament_hand():
    h = parse_hand(TOURNAMENT)
    # the blinds, not "000/2" out of "1,000/2,000", and not the date's "2026/12"
    assert (h.small_blind, h.big_blind) == (1000.0, 2000.0)
    assert h.stacks == {"Villain1": 45210.0, "Hero": 102500.0, "Villain2": 30000.0}
    pre = [(a.player, a.verb, a.amount) for a in h.actions["preflop"]]
    assert pre[:3] == [("Villain1", "antes", 250.0), ("Hero", "antes", 250.0),
                       ("Villain2", "antes", 250.0)]
    assert pre[3:] == [("Villain2", "posts", 1000.0), ("Villain1", "posts", 2000.0),
                       ("Hero", "raises", 4000.0), ("Villain2", "folds", 0.0),
                       ("Villain1", "calls", 2000.0)]
    flop = [(a.verb, a.amount) for a in h.actions["flop"]]
    assert flop == [("checks", 0.0), ("bets", 5500.0), ("raises", 17500.0), ("raises", 41210.0),
                    ("calls", 23710.0)]
    assert "Hero raises 4000" in h.street_summary("preflop")
    assert h.board == ["Kd", "7c", "2h", "3s", "9d"]


def test_cash_amounts_with_dollars_and_commas():
    h = parse_hand("""PokerStars Hand #9: Hold'em No Limit ($5/$10 USD) - 2026/12/01 20:15:00 ET
Seat 1: Hero ($1,234.56 in chips)
Seat 2: Villain ($2,000 in chips)
Hero: posts small blind $5
Villain: posts big blind $10
*** HOLE CARDS ***
Dealt to Hero [Qs Qd]
Hero: raises $25 to $35
Villain: raises $1,965 to $2,000 and is all-in
Hero: calls $1,199.56 and is all-in
""")
    assert (h.small_blind, h.big_blind) == (5.0, 10.0)
    assert h.stacks == {"Hero": 1234.56, "Villain": 2000.0}
    assert [a.amount for a in h.actions["preflop"]][2:] == [35.0, 2000.0, 1199.56]


def test_ante_by_unseated_player_is_rejected():
    bad = TOURNAMENT.replace("Villain2: posts the ante", "Ghost: posts the ante")
    with pytest.raises(ParseError, match="Ghost"):
        parse_hand(bad)
