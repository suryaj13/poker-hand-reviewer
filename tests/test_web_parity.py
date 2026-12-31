"""The browser app (docs/engine.js) must parse hands and run the pipeline like the Python."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from test_graph import ScriptedLLM, good

from handreview.graph import review_hand
from handreview.parser import parse_hand

ROOT = Path(__file__).resolve().parents[1]
HANDS = sorted((ROOT / "data" / "hands").glob("sample_*.txt"))


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_parser_and_pipeline_match_python():
    out = json.loads(subprocess.run(["node", str(ROOT / "docs" / "parity.js"), *map(str, HANDS)],
                                    capture_output=True, text=True, check=True).stdout)
    for path, js in zip(HANDS, out["hands"], strict=True):
        py = parse_hand(path.read_text())
        assert (js["id"], js["small_blind"], js["big_blind"]) == (py.id, py.small_blind, py.big_blind)
        assert (js["stacks"], js["hero"], js["hero_cards"], js["board"]) == (
            py.stacks, py.hero, py.hero_cards, py.board)
        assert js["actions"] == {s: [[a.player, a.verb, a.amount] for a in acts]
                                 for s, acts in py.actions.items()}
    for path in HANDS:
        assert (ROOT / "docs" / "hands" / path.name).read_text() == path.read_text()

    lazy_turn = json.dumps({"street": "turn", "hero_action": "check", "grade": "meh",
                            "reason": "?", "better_line": ""})
    lazy_river = json.dumps({"street": "river", "hero_action": "fold", "grade": "mistake",
                             "reason": "bad fold", "better_line": ""})
    fixed_river = good("river", "mistake").replace(
        '"better_line": ""', '"better_line": "call, villain bluffs missed draws here"')
    llm = ScriptedLLM(["flop", "turn", "river"], {
        "flop": [good("flop")], "turn": [lazy_turn], "river": [lazy_river, fixed_river]})
    py = review_hand(parse_hand(HANDS[0].read_text()), llm, max_rounds=2)
    js = out["report"]
    assert (js["rounds"], js["unresolved"], js["errors"]) == (py["rounds"], py["unresolved"], py["errors"])
    assert [r["grade"] for r in js["reviews"]] == [r["grade"] for r in py["reviews"]]
    assert js["reviews"][-1]["better_line"] == py["reviews"][-1]["better_line"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_equity_matches_python():
    import random

    from handreview.equity import DECK, describe, equity, evaluate7

    rng = random.Random(7)
    hands = [rng.sample(DECK, 7) for _ in range(3000)]
    spots = []
    for path in HANDS:
        h = parse_hand(path.read_text())
        spots += [(h.hero_cards, h.board_on(s)) for s in ("preflop", "flop", "turn", "river")]
    from test_equity import FLUSH_SPOTS

    spots += FLUSH_SPOTS  # boards where the grouped exact enumeration has to get flushes right
    out = json.loads(subprocess.run(["node", str(ROOT / "docs" / "equity_parity.js")],
                                    input=json.dumps({"hands": hands, "spots": spots}),
                                    capture_output=True, text=True, check=True).stdout)
    assert out["scores"] == [evaluate7(h) for h in hands]
    for (hole, board), (desc, eq) in zip(spots, out["spots"], strict=True):
        assert desc == describe(hole, board)
        if len(board) >= 4:  # exact enumeration on both sides
            assert eq == pytest.approx(equity(hole, board), abs=1e-12)
        else:  # independent Monte Carlo runs
            assert eq == pytest.approx(equity(hole, board, iters=20000), abs=0.02)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_parser_matches_python_on_tournament_amounts(tmp_path):
    from test_parser import TOURNAMENT

    path = tmp_path / "tournament.txt"
    path.write_text(TOURNAMENT)
    js = json.loads(subprocess.run(["node", str(ROOT / "docs" / "parity.js"), str(path)],
                                   capture_output=True, text=True, check=True).stdout)["hands"][0]
    py = parse_hand(TOURNAMENT)
    assert (js["small_blind"], js["big_blind"], js["stacks"]) == (
        py.small_blind, py.big_blind, py.stacks)
    assert js["actions"] == {s: [[a.player, a.verb, a.amount] for a in acts]
                             for s, acts in py.actions.items()}
    # antes are dead money: 3 x 250 + blinds 1,000 + raise to 4,000 called by the big blind
    assert js["pots"]["preflop"] == 750 + 1000 + 4000 + 4000
    # flop: Hero 41,210 in, Villain1 all-in for 41,210 (17,500 + 23,710)
    assert js["pots"]["flop"] == 9750 + 41210 * 2


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_refuses_omaha_instead_of_using_holdem_math():
    from test_omaha import PLO

    script = ("import { parseHand } from './docs/engine.js';"
              "const text = process.argv[1];"
              "try { parseHand(text); console.log('parsed'); }"
              "catch (e) { console.log(e.constructor.name + ': ' + e.message); }")
    run = lambda text: subprocess.run(
        ["node", "--input-type=module", "-e", script, text], cwd=ROOT,
        capture_output=True, text=True, check=True).stdout
    assert run(PLO).startswith("ParseError: the web app reviews hold'em only ('Omaha'")
    assert run((ROOT / "data" / "hands" / "sample_1.txt").read_text()).strip() == "parsed"
