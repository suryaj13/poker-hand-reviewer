import json
import re
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from handreview.service import create_app
from handreview.trace import Tracer, node_of, price_for

SAMPLE = (Path(__file__).parent.parent / "data" / "hands" / "sample_1.txt").read_text()


class FakeLLM:
    """Answers the planner and every street, and reports token counts like a real adapter."""

    def __init__(self, fail_on: str | None = None):
        self.fail_on = fail_on

    def complete(self, prompt):
        if prompt.startswith("You are a poker coach"):
            return json.dumps({"focus": ["flop", "river"]}), {"prompt_tokens": 100, "completion_tokens": 10}
        street = re.search(r"on the (\w+) only", prompt).group(1)
        if street == self.fail_on:
            raise RuntimeError("upstream exploded")
        return json.dumps({"street": street, "hero_action": "x", "grade": "ok",
                           "reason": "standard play given ranges and stack depth", "better_line": ""}), {
            "prompt_tokens": 200, "completion_tokens": 40}

    def __call__(self, prompt):
        return self.complete(prompt)[0]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HANDREVIEW_PRICES", json.dumps({"fake:paid": [1.0, 2.0]}))
    app = create_app(str(tmp_path / "t.db"), llm_factory=lambda spec: FakeLLM(), allowed=["fake:paid", "llm7:x"])
    return TestClient(app)


def test_review_returns_report_and_a_priced_trace(client):
    r = client.post("/review", json={"hand": SAMPLE})
    assert r.status_code == 200
    body = r.json()
    assert [v["street"] for v in body["report"]["reviews"]] == ["flop", "river"]
    t = body["trace"]
    assert t["calls"] and sorted(c["node"] for c in t["calls"]) == ["plan", "review:flop", "review:river"]
    assert t["prompt_tokens"] == 500 and t["completion_tokens"] == 90
    assert t["cost_usd"] == pytest.approx((500 * 1.0 + 90 * 2.0) / 1e6)  # the price table, applied per call
    assert t["by_node"] == {"plan": {"calls": 1, "seconds": pytest.approx(t["by_node"]["plan"]["seconds"])},
                            "review": {"calls": 2, "seconds": pytest.approx(t["by_node"]["review"]["seconds"])}}


def test_requests_are_stored_and_aggregated(client):
    ids = [client.post("/review", json={"hand": SAMPLE, "model": m}).json()["id"] for m in ("fake:paid", "llm7:x", "llm7:x")]
    listing = client.get("/reviews").json()
    assert [r["id"] for r in listing] == ids[::-1] and all(r["ok"] for r in listing)
    one = client.get(f"/reviews/{ids[0]}").json()
    assert one["report"]["hand_id"] == "1001" and one["trace"]["calls"][0]["model"] == "fake:paid"
    m = client.get("/metrics").json()
    assert m["reviews"] == 3
    assert m["by_model"]["llm7:x"]["reviews"] == 2 and m["by_model"]["llm7:x"]["calls_per_review"] == 3
    assert m["by_model"]["llm7:x"]["cost_usd_per_review"] == 0  # keyless gateway is free
    assert m["by_model"]["fake:paid"]["cost_usd_per_review"] == pytest.approx(0.00068)
    assert client.get("/reviews/999").status_code == 404


def test_bad_requests_are_rejected_before_any_model_call(client):
    assert client.post("/review", json={"hand": SAMPLE, "model": "openai:gpt-secret"}).status_code == 400
    assert client.post("/review", json={"hand": "not a hand history"}).status_code == 422
    assert client.post("/review", json={"hand": SAMPLE, "max_rounds": 9}).status_code == 422
    assert client.get("/metrics").json()["reviews"] == 0


def test_a_failing_street_is_traced_and_reported_not_hidden(tmp_path):
    app = create_app(str(tmp_path / "t.db"), llm_factory=lambda spec: FakeLLM(fail_on="river"), allowed=["llm7:x"])
    c = TestClient(app)
    r = c.post("/review", json={"hand": SAMPLE})
    assert r.status_code == 200  # a provider error on one street must not take the request down
    body = r.json()
    assert body["report"]["unresolved"] == ["river"] and body["report"]["errors"]
    assert body["trace"]["failed_calls"] >= 1
    assert c.get("/metrics").json()["by_model"]["llm7:x"]["reviews_with_unresolved_streets"] == 1


def test_missing_key_is_a_503_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    c = TestClient(create_app(str(tmp_path / "t.db"), allowed=["openrouter:x:free"]))
    r = c.post("/review", json={"hand": SAMPLE})
    assert r.status_code == 503 and "OPENROUTER_API_KEY" in r.json()["detail"]


def test_prices_and_nodes():
    assert price_for("llm7:anything", {}) == (0.0, 0.0)
    assert price_for("openrouter:meta/llama:free", {}) == (0.0, 0.0)
    assert price_for("anthropic:claude-sonnet-5-5", {}) is None  # unknown price is never guessed
    assert price_for("anthropic:x", {"anthropic:x": [3, 15]}) == (3, 15)
    assert node_of("You are a poker coach. Given") == "plan" and node_of("Review hero's play on the turn only.") == "review:turn"
    t = Tracer(lambda p: "plain callable, no usage", "anthropic:x", prices={})
    t("hello")
    assert t.summary()["cost_usd"] is None and t.calls[0].node == "other"
