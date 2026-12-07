import io
import json
import urllib.error

import pytest

from handreview import bench, models
from handreview.llm import OpenAICompatLLM

SPOTS = bench.load_spots()


def test_spot_set_is_balanced_and_consistent():
    assert len(SPOTS) == 200
    for villain in {s["villain"] for s in SPOTS}:
        mine = [s for s in SPOTS if s["villain"] == villain]
        assert sum(s["best"] == "call" for s in mine) == sum(s["best"] == "fold" for s in mine) == 20
    for s in SPOTS:
        assert s["best"] == ("call" if s["ev_call_bb"] > 0 else "fold")
        assert abs(s["ev_call_bb"]) >= 0.5
        # EV(call) = equity * (pot + call) - call, where pot already holds the villain's bet
        ev = s["equity_vs_range"] * (s["pot_bb"] + s["to_call_bb"]) - s["to_call_bb"]
        assert ev == pytest.approx(s["ev_call_bb"], abs=0.02)
        assert s["need_equity"] == pytest.approx(s["to_call_bb"] / (s["pot_bb"] + s["to_call_bb"]), abs=1e-3)
        assert len(s["hero"]) == 2 and len(s["board"]) == 5 and s["streets"]["river"]


def test_conditions_add_information_in_order():
    s = SPOTS[0]
    history, facts, read = (bench.prompt(s, c) for c in bench.CONDITIONS)
    assert "Computed:" not in history and "Read on the villain" not in history
    assert "Computed:" in facts and "Read on the villain" not in facts
    assert "Computed:" in read and s["villain_name"] in read
    # the answer is never in the prompt
    for text in (history, facts, read):
        assert str(s["equity_vs_range"]) not in text and "ev_call" not in text


def test_baselines_bracket_everything():
    b = bench.baselines(SPOTS)
    assert b["oracle (exact range)"]["ev_loss_bb"] == 0 and b["oracle (exact range)"]["accuracy"] == 1
    assert b["always call"]["accuracy"] == b["always fold"]["accuracy"] == 0.5
    assert b["always call"]["ev_loss_bb"] + b["always fold"]["ev_loss_bb"] == pytest.approx(
        2 * b["coin flip"]["ev_loss_bb"], abs=1e-3)
    assert {f"bot: {k}" for k in ("nit", "station", "tag", "maniac", "balanced")} <= b.keys()


def test_run_scores_resumes_and_counts_unanswered(tmp_path):
    spots = SPOTS[:10]
    calls = []

    def caller(prompt):
        calls.append(prompt)
        return '```json\n{"action": "CALL", "reason": "price is fine"}\n```'

    res = bench.run_model("fake:caller", caller, spots, ("history",), out_dir=tmp_path, log=lambda *_: None)
    assert res["conditions"]["history"] == {**bench.summarize(spots, [1.0] * 10), "no_answer": 0,
                                           "median_seconds": res["conditions"]["history"]["median_seconds"]}
    n = len(calls)
    bench.run_model("fake:caller", caller, spots, ("history",), out_dir=tmp_path, log=lambda *_: None)
    assert len(calls) == n  # resumed from the .jsonl, no new calls

    res = bench.run_model("fake:mute", lambda p: "I would rather not say", spots, ("history",),
                          out_dir=tmp_path, log=lambda *_: None)
    h = res["conditions"]["history"]
    assert h["no_answer"] == 10 and h["accuracy"] == 0  # no answer is scored as the wrong play


def test_report_marks_an_empty_leaderboard(tmp_path):
    assert "No model has been run yet" in bench.report(SPOTS, tmp_path)
    bench.run_model("fake:caller", lambda p: '{"action": "call"}', SPOTS, ("history",), out_dir=tmp_path,
                    log=lambda *_: None)
    table = bench.report(SPOTS, tmp_path)
    assert "**fake:caller** (history)" in table and "No model has been run yet" not in table


class _Res(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False


def test_openai_compatible_adapter_retries_then_succeeds():
    seen, naps = [], []

    def opener(req, timeout):
        seen.append(req)
        if len(seen) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "slow down", {"Retry-After": "7"}, None)
        return _Res(json.dumps({"choices": [{"message": {"content": "hi"}}],
                                "usage": {"prompt_tokens": 5, "completion_tokens": 1}}).encode())

    llm = OpenAICompatLLM("m", "https://example.test/v1/", "k", sleep=naps.append, opener=opener)
    assert llm("hello") == "hi"
    assert naps == [7.0] and llm.usage == {"calls": 1, "prompt_tokens": 5, "completion_tokens": 1, "retries": 1}
    assert seen[0].full_url == "https://example.test/v1/chat/completions"
    assert seen[0].get_header("Authorization") == "Bearer k"


def test_openai_compatible_adapter_does_not_retry_a_bad_request():
    def opener(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, io.BytesIO(b"no such model"))

    with pytest.raises(RuntimeError, match="HTTP 400"):
        OpenAICompatLLM("m", "https://example.test/v1", sleep=lambda s: None, opener=opener)("x")


def test_model_specs(monkeypatch):
    assert models.split("openrouter:meta-llama/llama-3.3-70b-instruct:free") == (
        "openrouter", "meta-llama/llama-3.3-70b-instruct:free")
    with pytest.raises(ValueError, match="provider:model"):
        models.split("claude-sonnet-5-5")
    with pytest.raises(ValueError, match="unknown provider"):
        models.resolve("nope:x")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        models.resolve("openrouter:x:free")
    monkeypatch.setenv("LLM7_API_KEY", "k7")
    free = models.resolve("llm7:some-model")
    assert free.base_url == "https://api.llm7.io/v1" and free.api_key == "k7"

    def listing(req, timeout):
        return _Res(json.dumps({"data": [{"id": "text-embed-3"}, {"id": "models/zeta-chat"}, {"id": "alpha-chat"}]}).encode())

    assert models.auto("llm7", 5, opener=listing) == ["llm7:alpha-chat", "llm7:zeta-chat"]
    assert models.auto("llm7", 5, only="zeta", opener=listing) == ["llm7:zeta-chat"]


def test_a_refused_key_stops_the_run_instead_of_scoring_it(tmp_path):
    def refusing(prompt):
        raise RuntimeError("m: HTTP 401 b'{\"error\":\"invalid key\"}'")

    spots = bench.load_spots()[:5]
    with pytest.raises(RuntimeError, match="nothing was scored"):
        bench.run_model("llm7:m", refusing, spots, out_dir=tmp_path, log=lambda *_: None)
    assert not list(tmp_path.glob("*.json"))
    assert (tmp_path / "llm7-m.jsonl").read_text() == ""


def test_a_used_up_allowance_pauses_the_run_and_resumes_later(tmp_path):
    calls = {"n": 0}

    def limited(prompt):
        calls["n"] += 1
        if calls["n"] > 3:
            raise RuntimeError("m: gave up after 5 attempts (HTTP 429)")
        return '{"action": "call", "reason": "x"}'

    spots, quiet = bench.load_spots()[:5], lambda *_: None
    first = bench.run_model("x:m", limited, spots, ("history",), out_dir=tmp_path, log=quiet)
    assert first["conditions"] == {}  # 3 of 5 answered: not scored yet, and the 429 is not a wrong answer
    assert len((tmp_path / "x-m.jsonl").read_text().splitlines()) == 3
    budget = bench.run_model("x:m", lambda p: '{"action": "fold"}', spots, ("history",), max_calls=1, out_dir=tmp_path, log=quiet)
    assert budget["conditions"] == {}
    done = bench.run_model("x:m", lambda p: '{"action": "fold"}', spots, ("history",), out_dir=tmp_path, log=quiet)
    assert done["conditions"]["history"]["no_answer"] == 0
