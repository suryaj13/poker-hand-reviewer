import json

import pytest

from handreview import bench, verdicts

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
