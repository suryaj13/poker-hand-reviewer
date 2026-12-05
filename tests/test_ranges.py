from pathlib import Path

import pytest

from handreview.equity import equity
from handreview.graph import equity_line
from handreview.parser import parse_hand
from handreview.ranges import PRESETS, RangeError, equity_vs_range, infer_range, parse_range

HANDS = Path(__file__).parent.parent / "data" / "hands"


def load(n: int):
    return parse_hand((HANDS / f"sample_{n}.txt").read_text())


@pytest.mark.parametrize("spec,n", [
    ("AA", 6), ("AKs", 4), ("AKo", 12), ("AK", 16), ("KA", 16),
    ("77+", 48), ("22-55", 24), ("55-22", 24), ("ATs+", 16), ("K9s-K6s", 16),
    ("AhKh", 1), ("", 1326), ("AKs, AK", 16), ("AhKh, AKs", 4),
])
def test_parse_range_counts(spec, n):
    assert len(parse_range(spec)) == n


def test_parse_range_contents():
    assert set(map(frozenset, parse_range("AKs"))) == {
        frozenset((f"A{s}", f"K{s}")) for s in "cdhs"}
    assert {c[0][0] + c[1][0] for c in parse_range("ATs+")} == {"AT", "AJ", "AQ", "AK"}
    assert all(c[0][1] != c[1][1] for c in parse_range("QJo"))
    assert len(parse_range(PRESETS["3-bet"])) == 30 + 8 + 12 + 8


@pytest.mark.parametrize("bad", ["AAs", "XY", "AK-QJ", "22-AKs", "77-ATs", "AhAh", "AK,,QQ",
                                 "AKs-AQo", "A"])
def test_parse_range_rejects_garbage(bad):
    with pytest.raises(RangeError):
        parse_range(bad)


def test_equity_vs_full_range_equals_random_hand_equity():
    hero, board = ["Ah", "Kd"], ["Ks", "7d", "2c", "9h"]
    assert equity_vs_range(hero, board, parse_range("")) == pytest.approx(equity(hero, board),
                                                                          abs=1e-12)
    pre = equity_vs_range(["Ah", "Ad"], [], parse_range(""), iters=6000)
    assert pre == pytest.approx(0.85, abs=0.02)


def test_equity_vs_narrow_range_exact():
    board = ["2c", "7d", "9h", "Js", "3c"]
    assert equity_vs_range(["Ah", "Ad"], board, parse_range("KK")) == 1.0
    assert equity_vs_range(["Kh", "Kd"], board, parse_range("AA")) == 0.0
    assert equity_vs_range(["Ah", "Kd"], board, parse_range("AcKh")) == 0.5  # chop


def test_equity_vs_range_drops_blocked_combos_and_rejects_empty():
    # hero holds two aces: only one AA combo (AcAs) is left for villain
    assert equity_vs_range(["Ah", "Ad"], ["2c", "7d", "9h", "Js", "3c"],
                           parse_range("AA, KK")) == pytest.approx((0.5 + 6) / 7)
    with pytest.raises(RangeError):
        equity_vs_range(["Ah", "Ad"], ["Ac", "7d", "9h"], parse_range("AhAc, AdAc"))


def test_infer_range_reads_preflop_roles():
    assert infer_range(load(1), "flop").steps == ["call vs raise preflop"]
    assert infer_range(load(2), "preflop").steps == ["3-bet preflop"]
    assert infer_range(load(3), "preflop").steps == ["open-raise preflop"]
    # hero acts first preflop in hand 1, so villain hasn't shown anything yet
    assert infer_range(load(1), "preflop").steps == ["any two preflop"]


def test_infer_range_picks_live_villain_in_multiway_pot():
    vr = infer_range(load(2), "flop")
    assert vr.villain == "Reg"  # Fish folded preflop


def test_infer_range_narrows_on_postflop_aggression():
    h = load(2)
    pre, flop = infer_range(h, "preflop"), infer_range(h, "flop")
    assert flop.steps == ["3-bet preflop", "bet flop"]
    assert len(flop.combos) < len(pre.combos)
    board = h.board_on("flop")
    assert not any(set(c) & (set(board) | set(h.hero_cards)) for c in flop.combos)


def test_infer_range_ignores_actions_after_heros_last_decision():
    # hand 3 flop: villain bets, hero raises, villain calls. Hero's decision only saw the bet.
    assert infer_range(load(3), "flop").steps == ["open-raise preflop", "bet flop"]
    assert infer_range(load(3), "turn").steps[-1] == "call flop"


def test_infer_range_none_when_everyone_folded():
    h = parse_hand("""PokerStars Hand #9: Hold'em No Limit ($1/$2 USD)
Seat 1: Hero ($200 in chips)
Seat 2: V ($200 in chips)
Hero: posts small blind $1
V: posts big blind $2
Dealt to Hero [Ah Kd]
Hero: raises 4 to 6
V: folds""")
    assert infer_range(h, "preflop") is None
    assert "likely range" not in equity_line(h, "preflop")


def test_range_equity_lands_in_reviewer_prompt():
    line = equity_line(load(2), "flop")
    assert "equity vs a random hand" in line
    assert "equity vs Reg's likely range (3-bet preflop, then bet flop," in line
    # a 3-bet-and-bet range crushes JJ on Q83 far more than a random hand does
    h = load(2)
    vr = infer_range(h, "flop")
    assert equity_vs_range(h.hero_cards, h.board_on("flop"), vr.combos) < equity(
        h.hero_cards, h.board_on("flop")) - 0.3
