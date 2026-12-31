"""Batch mode: review every hand in a session export and roll the results up.

    handreview-batch session.txt --model llm7:<id> --out reviews.jsonl --summary summary.json

A session export is many PokerStars hand histories back to back. This module
  1. splits the export into hands and drops each hand's *** SUMMARY *** block (it repeats the
     seats in a different format and the hand parser doesn't need it),
  2. skips hands where hero made no decision (folded preflop, or posted a blind and was walked),
     which is most of a real session and would otherwise be most of the model bill,
  3. reviews the rest concurrently, one Tracer per hand so every call is attributed to its hand,
  4. isolates failures: a hand that won't parse or whose review raises becomes one error row,
     the rest of the session still gets reviewed,
  5. appends one JSON line per hand as soon as it finishes, so a crashed run can `--resume`
     without paying again for hands already reviewed.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .graph import review_hand
from .llm import LLM
from .parser import Hand, ParseError, parse_hand
from .trace import Tracer, summarize

_HAND_START = re.compile(r"^.*\bHand #\w+", re.MULTILINE)
_SUMMARY = re.compile(r"^\*\*\* SUMMARY \*\*\*.*", re.MULTILINE | re.DOTALL)
DECISIONS = {"checks", "calls", "bets", "raises"}
GRADE_ORDER = ("blunder", "mistake", "ok", "good")


def split_session(text: str) -> list[str]:
    """Split an export into one text per hand, in order, with SUMMARY blocks removed.

    Anything before the first hand header (a BOM, a banner) is ignored. Raises ParseError if the
    text contains no hand header at all, because that is almost certainly the wrong file.
    """
    text = text.lstrip("﻿").replace("\r\n", "\n")
    starts = [m.start() for m in _HAND_START.finditer(text)]
    if not starts:
        raise ParseError("no 'Hand #<id>' header found; is this a hand history export?")
    chunks = [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)])]
    return [_SUMMARY.sub("", c).strip() for c in chunks]


def hero_decided(hand: Hand) -> bool:
    """True if hero checked, called, bet or raised at least once. Folding or posting is not a spot
    worth a model call: a preflop fold has no context to review."""
    return any(a.player == hand.hero and a.verb in DECISIONS
               for street in hand.actions.values() for a in street)


@dataclass
class HandResult:
    index: int  # position in the export, 0-based
    hand_id: str | None
    status: str  # reviewed | skipped | duplicate | parse_error | review_error | resumed
    report: dict | None = None
    error: str | None = None
    wall_seconds: float = 0.0
    calls: list[dict] = field(default_factory=list)


def _load_done(path: Path) -> dict[str, dict]:
    """Rows already reviewed in a previous run of the same --out file, keyed by hand id."""
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line cut off by a crash; that hand is simply redone
            if row.get("status") in ("reviewed", "resumed") and row.get("hand_id"):
                done[row["hand_id"]] = row
    return done


def review_session(text: str, llm: LLM, spec: str, *, concurrency: int = 4, max_rounds: int = 2,
                   skip_trivial: bool = True, done: dict[str, dict] | None = None,
                   on_result: Callable[[HandResult], None] | None = None,
                   review: Callable[..., dict] = review_hand) -> list[HandResult]:
    """Review every hand in `text`; returns one HandResult per hand, in export order.

    `done` maps hand ids to rows from an earlier run; those hands are not sent to the model again.
    `on_result` is called once per hand: first for every hand that needs no model call (skipped,
    duplicate, unparseable, resumed), then from worker threads, one at a time, as reviews finish.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    done = done or {}
    results: list[HandResult | None] = []
    todo: list[tuple[int, Hand]] = []
    seen: set[str] = set()
    for i, chunk in enumerate(split_session(text)):
        try:
            hand = parse_hand(chunk)
        except ParseError as e:
            results.append(HandResult(i, _id_of(chunk), "parse_error", error=str(e)))
            continue
        if hand.id in seen:
            results.append(HandResult(i, hand.id, "duplicate"))
        elif hand.id in done:
            row = done[hand.id]
            results.append(HandResult(i, hand.id, "resumed", report=row.get("report"),
                                      wall_seconds=row.get("wall_seconds", 0.0), calls=row.get("calls", [])))
        elif skip_trivial and not hero_decided(hand):
            results.append(HandResult(i, hand.id, "skipped"))
        else:
            results.append(None)
            todo.append((i, hand))
        seen.add(hand.id)

    lock = threading.Lock()
    for r in results:
        if r is not None and on_result:
            on_result(r)

    def run(item: tuple[int, Hand]) -> HandResult:
        i, hand = item
        tracer = Tracer(llm, spec)
        t0 = time.perf_counter()
        try:
            res = HandResult(i, hand.id, "reviewed", report=review(hand, tracer, max_rounds=max_rounds))
        except Exception as e:  # noqa: BLE001 - one bad hand must not sink the session
            res = HandResult(i, hand.id, "review_error", error=f"{type(e).__name__}: {e}"[:300])
        res.wall_seconds = round(time.perf_counter() - t0, 4)
        res.calls = [asdict(c) for c in tracer.calls]
        if on_result:
            with lock:
                on_result(res)
        return res

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for res in pool.map(run, todo):
            results[res.index] = res
    return results  # type: ignore[return-value]


def _id_of(chunk: str) -> str | None:
    m = re.search(r"Hand #(\w+)", chunk)
    return m.group(1) if m else None


def summarize_session(results: Iterable[HandResult]) -> dict:
    """Session totals: hands by status, street grades, the worst spots, and the merged call trace."""
    results = list(results)
    reviewed = [r for r in results if r.status in ("reviewed", "resumed") and r.report]
    grades: Counter = Counter()
    spots = []
    for r in reviewed:
        for rv in r.report["reviews"]:
            grades[rv["grade"]] += 1
            if rv["grade"] in ("mistake", "blunder"):
                spots.append({"hand_id": r.hand_id, "street": rv["street"], "grade": rv["grade"],
                              "better_line": rv.get("better_line", "")})
    spots.sort(key=lambda s: (GRADE_ORDER.index(s["grade"]), s["hand_id"]))
    calls = [c for r in results for c in r.calls]
    return {
        "hands": len(results),
        "by_status": dict(Counter(r.status for r in results)),
        "grades": {g: grades[g] for g in GRADE_ORDER if grades[g]},
        "hands_with_unresolved_streets": sum(bool(r.report["unresolved"]) for r in reviewed),
        "worst_spots": spots,
        "errors": [{"hand_id": r.hand_id, "status": r.status, "error": r.error}
                   for r in results if r.error],
        "trace": summarize(calls),
    }


def main(argv: list[str] | None = None, llm_factory: Callable[[str], LLM] | None = None) -> dict:
    p = argparse.ArgumentParser(prog="handreview-batch", description="Review every hand in a session export.")
    p.add_argument("session_file")
    p.add_argument("--model", default="anthropic:claude-sonnet-5-5", help="provider:model (see models.py)")
    p.add_argument("--out", default="reviews.jsonl", help="one JSON line per hand, appended as hands finish")
    p.add_argument("--summary", help="also write the session summary to this file")
    p.add_argument("--concurrency", type=int, default=4, help="hands reviewed at once")
    p.add_argument("--max-rounds", type=int, default=2)
    p.add_argument("--all", action="store_true", help="also review hands where hero made no decision")
    p.add_argument("--resume", action="store_true", help="skip hands already reviewed in --out")
    args = p.parse_args(argv)

    if llm_factory is None:
        from .models import resolve as llm_factory
    out = Path(args.out)
    done = _load_done(out) if args.resume else {}
    out.write_text("")  # rewritten in full; resumed hands are copied over before any model call
    with out.open("a") as fh:
        def write(r: HandResult) -> None:
            fh.write(json.dumps(asdict(r)) + "\n")
            fh.flush()

        results = review_session(Path(args.session_file).read_text(), llm_factory(args.model), args.model,
                                 concurrency=args.concurrency, max_rounds=args.max_rounds,
                                 skip_trivial=not args.all, done=done, on_result=write)
    summary = summarize_session(results)
    text = json.dumps(summary, indent=2)
    if args.summary:
        Path(args.summary).write_text(text + "\n")
    print(text)
    return summary


if __name__ == "__main__":
    main()
