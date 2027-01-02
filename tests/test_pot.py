"""Pot math at hero's decisions: pot, price, required equity with side pots, SPR."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_graph import SAMPLE, ScriptedLLM, good
from test_parser import TOURNAMENT

from handreview.graph import review_hand
from handreview.parser import STREETS, parse_hand
from handreview.pot import decisions, pot_line

HANDS = Path(__file__).parent.parent / "data" / "hands"

SHORT_STACK = """PokerStars Hand #77: Hold'em No Limit ($1/$2 USD)
Seat 1: Hero ($50 in chips)
Seat 2: Alice ($300 in chips)
Seat 3: Bob ($300 in chips)
Alice: posts small blind $1
Bob: posts big blind $2
*** HOLE CARDS ***
Dealt to Hero [9s 9d]
Hero: calls 2
Alice: raises 298 to 300 and is all-in
Bob: calls 298 and is all-in
Hero: folds
"""


def _row(d):
    return (d.street, d.action.verb, d.pot, d.to_call, d.winnable, d.behind, d.effective)


def test_heads_up_sample_by_hand():
    # preflop 1+2; hero raises to 6, villain calls: 12. flop bet 8 called: 28. river bet 30.
    got = [_row(d) for d in decisions(parse_hand(SAMPLE))]
    assert got == [
        ("preflop", "raises", 3, 1, 4, 199, 178),
        ("flop", "bets", 12, 0, 12, 194, 174),
        ("turn", "checks", 28, 0, 28, 186, 166),
        ("river", "folds", 58, 30, 88, 186, 136),
    ]
    river = decisions(parse_hand(SAMPLE))[-1]
    assert river.required_equity == pytest.approx(30 / 88)
    assert river.spr == pytest.approx(136 / 58)


def test_three_way_with_a_fold_before_hero_calls():
    h = parse_hand((HANDS / "sample_2.txt").read_text())
    d = decisions(h)
    # hero's call of the 3-bet: Reg 10, Fish's dead big blind 1, hero 3 in; 7 more to call
    assert _row(d[1]) == ("preflop", "calls", 14, 7, 21, 97, 97)
    # river: hero has 35 in and 65 behind, Reg has 40 left after betting 45
    assert _row(d[-1]) == ("river", "folds", 116, 45, 161, 65, 40)


def test_antes_are_in_the_pot_but_not_the_price():
    d = decisions(parse_hand(TOURNAMENT))
    assert [x.action.verb for x in d] == ["raises", "bets", "raises"]
    first = d[0]
    # 3 x 250 antes + 1,000 + 2,000 blinds; hero owes the 2,000 big blind
    assert (first.pot, first.to_call, first.winnable) == (3750, 2000, 5750)
    # preflop ends at 750 antes + the folded 1,000 small blind + 4,000 + 4,000 = 9,750; on the
    # flop hero bet 5,500 and villain raised to 17,500: 12,000 more into 9,750 + 5,500 + 17,500
    raise_back = d[2]
    assert (raise_back.pot, raise_back.to_call) == (32750, 12000)
    # villain1 started with 45,210 and has 45,210 - 250 - 4,000 - 17,500 behind
    assert raise_back.effective == 45210 - 250 - 4000 - 17500


def test_all_in_call_for_less_only_plays_for_the_main_pot():
    d = decisions(parse_hand(SHORT_STACK))[-1]
    assert d.pot == 602 and d.behind == 48
    assert d.to_call == 48  # capped at hero's stack, not the 298 the shove costs
    # hero can win at most 50 from each opponent: 50 + 50 + its own 2 + 48
    assert d.winnable == 150
    assert d.required_equity == pytest.approx(48 / 150)
    assert d.effective == 0  # nobody left behind to bet against


def test_pot_line_text():
    h = parse_hand(SAMPLE)
    assert pot_line(h, "river") == (
        "Pot math: before hero folds: facing 30 to call into 58 (pot 88 after the call), a call "
        "needs 34% equity; effective stack 136 (SPR 2.3).")
    assert pot_line(h, "turn") == ("Pot math: before hero checks: pot 28, nothing to call; "
                                   "effective stack 166 (SPR 5.9).")
    flop = pot_line(parse_hand((HANDS / "sample_3.txt").read_text()), "flop")
    assert flop.count("before hero") == 2  # a check, then a check-raise


def test_no_line_for_a_street_without_a_hero_decision():
    h = parse_hand(TOURNAMENT)
    assert pot_line(h, "turn") == ""  # both all-in: the turn and river have no actions


def test_reviewer_prompt_carries_the_pot_math():
    prompts = []

    class Recording(ScriptedLLM):
        def __call__(self, prompt):
            prompts.append(prompt)
            return super().__call__(prompt)

    review_hand(parse_hand(SAMPLE), Recording(["river"], {"river": [good("river")]}))
    river = next(p for p in prompts if re.search(r"on the river only", p))
    assert "facing 30 to call into 58" in river and "a call needs 34% equity" in river


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_engine_prints_the_same_pot_math(tmp_path):
    paths = sorted(HANDS.glob("sample_*.txt"))
    for name, text in (("tournament.txt", TOURNAMENT), ("short.txt", SHORT_STACK)):
        (tmp_path / name).write_text(text)
        paths.append(tmp_path / name)
    root = Path(__file__).resolve().parents[1]
    out = json.loads(subprocess.run(["node", str(root / "docs" / "parity.js"), *map(str, paths)],
                                    capture_output=True, text=True, check=True).stdout)
    for path, js in zip(paths, out["hands"], strict=True):
        h = parse_hand(path.read_text())
        assert js["pot_lines"] == {s: pot_line(h, s) for s in STREETS}, path.name


def test_rounding_halves_up_in_both_languages():
    from handreview.pot import _one_dp, _pct

    assert (_pct(0.125), _pct(0.335), _one_dp(1.25), _one_dp(float("inf"))) == (
        "13%", "34%", "1.3", "-")
