import json
import re
import threading
from pathlib import Path

import pytest

from handreview.graph import review_hand
from handreview.llm import LLMError, call_json
from handreview.parser import parse_hand

SAMPLE = (Path(__file__).parent.parent / "data" / "hands" / "sample_1.txt").read_text()


class ScriptedLLM:
    """Fake LLM: answers the planner, and per-street reviews from a script."""

    def __init__(self, focus, reviews):
        self.focus, self.reviews = focus, reviews  # street -> list of responses (one per round)
        self.calls: dict[str, int] = {}
        self.lock = threading.Lock()

    def __call__(self, prompt: str) -> str:
        if prompt.startswith("You are a poker coach"):
            return json.dumps({"focus": self.focus})
        street = re.search(r"on the (\w+) only", prompt).group(1)
        with self.lock:
            n = self.calls.get(street, 0)
            self.calls[street] = n + 1
        script = self.reviews[street]
        return script[min(n, len(script) - 1)]


def good(street, grade="ok"):
    return json.dumps({
        "street": street, "hero_action": "x", "grade": grade,
        "reason": "standard play given ranges and stack depth", "better_line": "",
    })


def test_happy_path_reviews_focus_streets_in_parallel():
    llm = ScriptedLLM(["flop", "river"], {"flop": [good("flop")], "river": [good("river")]})
    report = review_hand(parse_hand(SAMPLE), llm)
    assert [r["street"] for r in report["reviews"]] == ["flop", "river"]
    assert report["unresolved"] == [] and report["rounds"] == 1


def test_judge_rejects_then_retry_fixes_it():
    lazy = json.dumps({"street": "river", "hero_action": "fold", "grade": "mistake",
                       "reason": "bad fold", "better_line": ""})
    llm = ScriptedLLM(["river"], {"river": [lazy, good("river", "mistake").replace(
        '"better_line": ""', '"better_line": "call, villain bluffs missed draws here"')]})
    report = review_hand(parse_hand(SAMPLE), llm)
    assert llm.calls["river"] == 2
    assert report["rounds"] == 2 and report["unresolved"] == []
    assert report["reviews"][0]["better_line"].startswith("call")


def test_gives_up_after_max_rounds_and_reports_it():
    lazy = json.dumps({"street": "turn", "hero_action": "check", "grade": "meh",
                       "reason": "?", "better_line": ""})
    llm = ScriptedLLM(["turn"], {"turn": [lazy]})
    report = review_hand(parse_hand(SAMPLE), llm, max_rounds=2)
    assert report["unresolved"] == ["turn"]


def test_call_json_retries_bad_json_then_succeeds():
    answers = iter(["not json", '```json\n{"a": 1}\n```'])
    assert call_json(lambda p: next(answers), "q", {"a"}, sleep=lambda s: None) == {"a": 1}


def test_call_json_times_out():
    def slow(prompt):
        threading.Event().wait(0.5)
        return "{}"

    with pytest.raises(LLMError) as e:
        call_json(slow, "q", {"a"}, retries=1, timeout_s=0.05, sleep=lambda s: None)
    assert len(e.value.reasons) == 2 and "timed out" in e.value.reasons[0]
