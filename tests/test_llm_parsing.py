import pytest

from handreview.llm import LLMError, call_json


def test_reasoning_before_the_answer_is_dropped():
    reply = '<thought>The villain is tight. {"action": "call"} would be wrong.\nPlan: fold.</thought>\n```json\n{"action": "fold", "reason": "no bluffs"}\n```'
    assert call_json(lambda p: reply, "q", {"action"}, retries=0)["action"] == "fold"
    assert call_json(lambda p: 'Sure. {"action": "call", "reason": "x"} Hope that helps.', "q", {"action"}, retries=0)["action"] == "call"


def test_a_reply_cut_off_inside_its_reasoning_is_a_failed_attempt_not_an_answer():
    with pytest.raises(LLMError, match="cut off inside the model's reasoning"):
        call_json(lambda p: '<thought>thinking about {"action": "call"} for a long time', "q", {"action"}, retries=0, sleep=lambda s: None)
