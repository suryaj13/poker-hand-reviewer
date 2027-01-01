import json
import re

import pytest

from handreview import bench, verdicts
from handreview.parser import parse_hand

SPOTS = bench.load_spots()


def coach(rule):
    """A scripted reviewer: rule(prompt) -> dict, returned as JSON text."""
    calls = []

    def llm(prompt):
        calls.append(prompt)
        return json.dumps({"street": "river", "hero_action": "x", "reason": "five words of real reasoning",
                           "better_line": "", **rule(prompt)})

    llm.calls = calls
    return llm


def honest(spot):
    """Knows the answer for `spot`: approves the right play, flags the wrong one with the fix."""
    def rule(prompt):
        if f"Hero chose to {spot['best']}." in prompt:
            return {"grade": "good"}
        return {"grade": "blunder", "better_line": f"hero should {spot['best']} here"}
    return rule


def test_cases_are_balanced_by_construction():
    cs = verdicts.cases(SPOTS)
    assert len(cs) == 2 * len(SPOTS)
    assert sum(a == s["best"] for s, a in cs) == len(SPOTS)


def test_prompt_keeps_spot_info_and_hides_the_answer():
    s = SPOTS[0]
    for cond in bench.CONDITIONS:
        text = verdicts.review_prompt(s, "call", cond)
        assert "Hero chose to call." in text
        assert "Decide the river" not in text and '"action"' not in text  # benchmark's own ask removed
        assert f"{s['to_call_bb']:g}bb to call" in text
        assert ("Computed:" in text) == (cond != "history")
        assert str(s["equity_vs_range"]) not in text and "ev_call" not in text
    with pytest.raises(ValueError):
        verdicts.review_prompt(s, "raise")


@pytest.mark.parametrize("grade,expected", [("good", "approve"), ("OK ", "approve"), ("Mistake", "flag"),
                                            ("blunder", "flag"), ("fine", None), ("", None)])
def test_verdict_from_grade(grade, expected):
    assert verdicts.verdict({"grade": grade}) == expected


@pytest.mark.parametrize("text,expected", [("Fold, villain never bluffs", "fold"), ("calling is fine", "call"),
                                           ("should have called", "call"), ("call or fold, close", None),
                                           ("raise all in", None), ("", None), ("recall the range", None)])
def test_named_action(text, expected):
    assert verdicts.named_action(text) == expected


def test_grade_review_rules():
    s = next(x for x in SPOTS if x["best"] == "fold")
    assert verdicts.grade_review(s, "fold", {"grade": "ok"})["verdict_ok"]
    assert not verdicts.grade_review(s, "fold", {"grade": "mistake", "better_line": "call"})["verdict_ok"]
    wrong = verdicts.grade_review(s, "call", {"grade": "mistake", "better_line": "fold, he has it"})
    assert wrong["verdict_ok"] and wrong["line_ok"]
    assert not verdicts.grade_review(s, "call", {"grade": "blunder", "better_line": "raise"})["line_ok"]
    assert not verdicts.grade_review(s, "call", {"grade": "good"})["verdict_ok"]
    missing = verdicts.grade_review(s, "call", None)
    assert missing["verdict"] is None and not missing["verdict_ok"] and "line_ok" not in missing


def test_baselines_bracket_the_score():
    b = verdicts.baselines(SPOTS)
    o = b["oracle (exact range)"]
    assert o["accuracy"] == o["stake_weighted_accuracy"] == o["better_line_ok"] == 1
    assert o["false_alarm_rate"] == o["miss_rate"] == 0 and o["contradictory_spots"] == 0
    for name in ("approve everything", "flag everything"):
        assert b[name]["accuracy"] == b[name]["stake_weighted_accuracy"] == 0.5
        assert b[name]["contradictory_spots"] == len(SPOTS)
    assert b["approve everything"]["miss_rate"] == 1 and b["flag everything"]["false_alarm_rate"] == 1
    # pot odds reviews consistently, so its verdicts are right exactly as often as its decisions
    assert b["pot odds vs a random hand"]["accuracy"] == bench.baselines(SPOTS)["pot odds vs a random hand"]["accuracy"]


def test_score_rejects_empty():
    with pytest.raises(ValueError):
        verdicts.score([])


def test_review_case_retries_a_bad_grade_then_gives_up():
    s = SPOTS[0]
    grades = iter(["solid", "good"])
    llm = coach(lambda p: {"grade": next(grades)})
    review, detail = verdicts.review_case(llm, s, "call")
    assert review["grade"] == "good" and detail == ""
    assert "not in" in llm.calls[1]  # the bad grade was fed back
    stubborn = coach(lambda p: {"grade": "solid"})
    review, detail = verdicts.review_case(stubborn, s, "call")
    assert review is None and "bad grade" in detail


def test_run_model_scores_resumes_and_stops_on_refusal(tmp_path):
    spots = SPOTS[:6]
    perfect = {s["id"]: s for s in spots}

    def rule(prompt):
        spot = next(s for s in perfect.values() if verdicts.review_prompt(s, "call") in prompt
                    or verdicts.review_prompt(s, "fold") in prompt)
        return honest(spot)(prompt)

    llm = coach(rule)
    res = verdicts.run_model("fake:coach", llm, spots, out_dir=tmp_path, log=lambda *_: None)
    assert res["accuracy"] == 1 and res["n"] == 12 and res["better_line_ok"] == 1
    assert len(llm.calls) == 12
    verdicts.run_model("fake:coach", llm, spots, out_dir=tmp_path, log=lambda *_: None)
    assert len(llm.calls) == 12  # every case was already in the log
    assert json.loads((tmp_path / "fake-coach-facts.json").read_text())["accuracy"] == 1

    def refuse(prompt):
        raise RuntimeError("m: HTTP 401 b'bad key'")

    with pytest.raises(RuntimeError, match="refused"):
        verdicts.run_model("fake:nokey", refuse, spots, out_dir=tmp_path, log=lambda *_: None)


def test_unparseable_reviews_count_as_wrong(tmp_path):
    spots = SPOTS[:3]
    res = verdicts.run_model("fake:junk", lambda p: "not json", spots, out_dir=tmp_path, log=lambda *_: None)
    assert res["accuracy"] == 0 and res["no_verdict"] == 6 and res["contradictory_spots"] == 0


# -- the full LangGraph pipeline on each spot's hand history ------------------------------------


def test_every_spot_renders_as_a_history_that_adds_up():
    for s in SPOTS:
        for action in verdicts.ACTIONS:
            hand = parse_hand(verdicts.spot_history(s, action))  # raises if pot or price disagree
            assert hand.hero_cards == s["hero"] and hand.board == s["board"]
            last = hand.actions["river"][-1]
            assert (last.player, last.verb) == ("Hero", action + "s")
            assert last.amount == (s["to_call_bb"] if action == "call" else 0)
            assert hand.big_blind == 1 and hand.stacks == {"Hero": 100, "Villain": 100}
            # every spot action survives, in order
            for street, acts in s["streets"].items():
                assert len(hand.actions[street]) == len(acts) + (2 if street == "preflop" else 0) \
                    + (1 if street == "river" else 0)


def test_spot_history_refuses_what_it_cannot_render():
    s = SPOTS[0]
    with pytest.raises(ValueError, match="call or fold"):
        verdicts.spot_history(s, "raise")
    with pytest.raises(ValueError, match="can't render"):
        verdicts.spot_history({**s, "streets": {**s["streets"], "flop": ["hero donks 3bb"]}}, "call")
    with pytest.raises(ValueError, match="adds up"):
        verdicts.spot_history({**s, "pot_bb": s["pot_bb"] + 1}, "call")


def pipeline_coach(spot, focus=("river",), river_grades=None):
    """A scripted LLM for the whole graph: the planner picks `focus`, street reviewers answer
    honestly about the river (or with `river_grades` in turn), other streets get 'ok'."""
    calls = []
    grades = iter(river_grades or ())

    def llm(prompt):
        calls.append(prompt)
        if "list which streets" in prompt:
            return json.dumps({"focus": list(focus)})
        street = re.search(r"on the (\w+) only", prompt)[1]
        review = {"street": street, "hero_action": "x", "reason": "five words of real reasoning",
                  "better_line": "", "grade": "ok"}
        if street == "river":
            if river_grades:
                review["grade"] = next(grades)
            elif f"Hero {spot['best']}s" not in prompt:
                review.update(grade="mistake", better_line=f"hero should {spot['best']} here")
        return json.dumps(review)

    llm.calls = calls
    return llm


def test_pipeline_review_grades_the_river_review():
    for s in SPOTS[:4]:
        for action in verdicts.ACTIONS:
            review, detail, rounds = verdicts.pipeline_review(pipeline_coach(s, ("flop", "river")), s, action)
            row = verdicts.grade_review(s, action, review)
            assert row["verdict_ok"] and row.get("line_ok", True) and detail == "" and rounds == 1


def test_pipeline_judge_retries_a_bad_river_grade():
    s = SPOTS[0]
    llm = pipeline_coach(s, river_grades=["solid", "good"])
    review, detail, rounds = verdicts.pipeline_review(llm, s, s["best"])
    assert review["grade"] == "good" and rounds == 2 and detail == ""
    assert "judge rejected your previous review" in llm.calls[-1]
    stubborn = pipeline_coach(s, river_grades=["solid", "solid"])
    review, detail, _ = verdicts.pipeline_review(stubborn, s, s["best"])
    assert review is None and "unresolved" in detail


def test_pipeline_that_skips_the_river_has_no_verdict(tmp_path):
    spots = SPOTS[:2]
    llm = pipeline_coach(spots[0], focus=("preflop",))
    res = verdicts.run_model("fake:planner", llm, spots, out_dir=tmp_path, log=lambda *_: None,
                             pipeline=True)
    assert res["condition"] == "pipeline" and res["no_verdict"] == 4 and res["accuracy"] == 0
    rows = [json.loads(x) for x in (tmp_path / "fake-planner-pipeline.jsonl").read_text().splitlines()]
    assert all(r["detail"] == "pipeline produced no river review" for r in rows)


def test_run_model_pipeline_scores_and_resumes(tmp_path):
    spots = SPOTS[:3]

    def llm(prompt):
        spot = next(s for s in spots if " ".join(s["hero"]) in prompt and " ".join(s["board"][:3]) in prompt
                    ) if "list which streets" not in prompt else spots[0]
        return pipeline_coach(spot)(prompt)

    res = verdicts.run_model("fake:graph", llm, spots, out_dir=tmp_path, log=lambda *_: None, pipeline=True)
    assert res["accuracy"] == 1 and res["n"] == 6 and res["better_line_ok"] == 1
    assert res["contradictory_spots"] == 0
    rows = [json.loads(x) for x in (tmp_path / "fake-graph-pipeline.jsonl").read_text().splitlines()]
    assert all(r["rounds"] == 1 for r in rows)

    def boom(prompt):
        raise AssertionError("resumed run must not call the model")

    assert verdicts.run_model("fake:graph", boom, spots, out_dir=tmp_path, log=lambda *_: None,
                              pipeline=True)["accuracy"] == 1
