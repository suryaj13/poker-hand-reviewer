import json
import re
import threading
import time
from pathlib import Path

import pytest

from handreview.batch import (
    _load_done,
    hero_decided,
    main,
    review_session,
    split_session,
    summarize_session,
)
from handreview.parser import ParseError, parse_hand

ROOT = Path(__file__).parent.parent
SESSION = (ROOT / "data" / "sessions" / "sample_session.txt").read_text()
SAMPLE = (ROOT / "data" / "hands" / "sample_1.txt").read_text()


class FakeLLM:
    """Plans every street hero played; grades the river a mistake and everything else ok.

    `fail_hand` makes every call for the hand holding those hole cards raise, `delay` makes calls slow
    so concurrency is observable, and `prompts` records what was sent.
    """

    def __init__(self, fail_hand: str | None = None, delay: float = 0.0):
        self.fail_hand, self.delay = fail_hand, delay
        self.prompts: list[str] = []
        self.lock = threading.Lock()
        self.active = self.peak = 0

    def complete(self, prompt):
        with self.lock:
            self.prompts.append(prompt)
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            time.sleep(self.delay)
            if self.fail_hand and self.fail_hand in prompt:
                raise RuntimeError("provider is down")
            if prompt.startswith("You are a poker coach"):
                streets = re.findall(r"^(preflop|flop|turn|river) \|", prompt, re.MULTILINE)
                return json.dumps({"focus": streets}), {"prompt_tokens": 100, "completion_tokens": 10}
            street = re.search(r"on the (\w+) only", prompt).group(1)
            grade = "mistake" if street == "river" else "ok"
            return json.dumps({"street": street, "hero_action": "x", "grade": grade,
                               "reason": "standard play given ranges and stack depth",
                               "better_line": "call, villain over-bluffs here" if grade == "mistake" else ""}), {
                "prompt_tokens": 200, "completion_tokens": 40}
        finally:
            with self.lock:
                self.active -= 1

    def __call__(self, prompt):
        return self.complete(prompt)[0]


def test_split_session_finds_every_hand_and_drops_summary_blocks():
    chunks = split_session("﻿" + SESSION.replace("\n", "\r\n"))
    assert [re.search(r"Hand #(\w+)", c).group(1) for c in chunks] == ["2001", "2002", "2003", "2004", "2005"]
    assert not any("SUMMARY" in c or "collected ($" in c for c in chunks)
    # without the strip, "Seat 2: Villain (small blind) collected ($4)" would parse as a seated player
    assert set(parse_hand(chunks[0]).stacks) == {"Hero", "Villain", "Reg"}


def test_split_session_rejects_text_with_no_hands():
    with pytest.raises(ParseError, match="no 'Hand #<id>' header"):
        split_session("just some notes\nno hands here\n")


def test_hero_decided_ignores_folds_and_walks():
    chunks = split_session(SESSION)
    assert [hero_decided(parse_hand(c)) for c in chunks[:4]] == [False, True, True, False]
    assert hero_decided(parse_hand(SAMPLE))


def test_review_session_statuses_and_only_decisions_reach_the_model():
    llm = FakeLLM()
    results = review_session(SESSION, llm, "fake:x", concurrency=2)
    assert [(r.hand_id, r.status) for r in results] == [
        ("2001", "skipped"), ("2002", "reviewed"), ("2003", "reviewed"), ("2004", "skipped"),
        ("2005", "parse_error")]
    assert "unseated player" in results[4].error
    # 2002: plan + 4 streets; 2003: plan + preflop. Skipped hands cost nothing.
    assert len(llm.prompts) == 7
    assert not any("7c 2d" in p or "9s 4h" in p for p in llm.prompts)
    assert {c["node"] for c in results[1].calls} == {"plan", "review:preflop", "review:flop",
                                                      "review:turn", "review:river"}


def test_skip_trivial_off_reviews_folded_hands_too():
    results = review_session(SESSION, FakeLLM(), "fake:x", skip_trivial=False)
    assert [r.status for r in results[:4]] == ["reviewed"] * 4


def test_one_failing_hand_does_not_sink_the_session():
    def explode(hand, llm, **kw):
        if hand.id == "2002":
            raise RuntimeError("graph blew up")
        from handreview.graph import review_hand
        return review_hand(hand, llm, **kw)

    results = review_session(SESSION, FakeLLM(), "fake:x", review=explode)
    assert results[1].status == "review_error" and "graph blew up" in results[1].error
    assert results[2].status == "reviewed"
    summary = summarize_session(results)
    assert summary["by_status"] == {"skipped": 2, "review_error": 1, "reviewed": 1, "parse_error": 1}
    assert {e["hand_id"] for e in summary["errors"]} == {"2002", "2005"}


def test_provider_errors_become_unresolved_streets_not_a_crash():
    results = review_session(SESSION, FakeLLM(fail_hand="Ah Kd"), "fake:x")
    r = results[1]
    assert r.status == "reviewed" and r.report["reviews"] == []
    assert any(not c["ok"] for c in r.calls)
    assert summarize_session(results)["hands_with_unresolved_streets"] == 1


def test_duplicate_hand_ids_are_reviewed_once():
    llm = FakeLLM()
    results = review_session(SAMPLE + "\n\n" + SAMPLE, llm, "fake:x")
    assert [r.status for r in results] == ["reviewed", "duplicate"]


def test_hands_run_concurrently_and_results_keep_export_order():
    many = "\n\n".join(SAMPLE.replace("#1001", f"#{9000 + i}") for i in range(6))
    llm = FakeLLM(delay=0.05)
    results = review_session(many, llm, "fake:x", concurrency=3)
    assert [r.hand_id for r in results] == [str(9000 + i) for i in range(6)]
    assert llm.peak > 1  # more than one model call in flight at once
    with pytest.raises(ValueError):
        review_session(many, llm, "fake:x", concurrency=0)


def test_summary_counts_grades_and_ranks_worst_spots():
    summary = summarize_session(review_session(SESSION, FakeLLM(), "fake:x"))
    assert summary["hands"] == 5
    assert summary["grades"] == {"mistake": 1, "ok": 4}
    assert summary["worst_spots"] == [{"hand_id": "2002", "street": "river", "grade": "mistake",
                                       "better_line": "call, villain over-bluffs here"}]
    assert summary["trace"]["calls"] == 7
    assert summary["trace"]["prompt_tokens"] == 2 * 100 + 5 * 200
    assert summary["trace"]["cost_usd"] is None  # no price for fake:x, so not guessed


def test_cli_writes_jsonl_and_resume_skips_paid_hands(tmp_path, capsys):
    session = tmp_path / "s.txt"
    session.write_text(SESSION)
    out, summ = tmp_path / "r.jsonl", tmp_path / "summary.json"
    first = FakeLLM()
    summary = main([str(session), "--model", "fake:x", "--out", str(out), "--summary", str(summ)],
                   llm_factory=lambda spec: first)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert sorted(r["hand_id"] for r in rows) == ["2001", "2002", "2003", "2004", "2005"]
    assert json.loads(summ.read_text()) == summary == json.loads(capsys.readouterr().out)

    # a crash cut the last line in half; resume trusts complete rows only
    out.write_text(out.read_text() + '{"hand_id": "2006", "sta')
    assert set(_load_done(out)) == {"2002", "2003"}
    second = FakeLLM()
    resumed = main([str(session), "--model", "fake:x", "--out", str(out), "--resume"],
                   llm_factory=lambda spec: second)
    assert second.prompts == []  # nothing was paid for twice
    assert resumed["by_status"]["resumed"] == 2 and resumed["grades"] == summary["grades"]
    assert resumed["trace"]["calls"] == 7  # the original calls are carried over, not lost
    assert len(out.read_text().splitlines()) == 5
    # resuming a resumed file still finds the reviewed hands
    assert set(_load_done(out)) == {"2002", "2003"}
