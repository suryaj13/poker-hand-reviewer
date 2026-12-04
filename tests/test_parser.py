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
