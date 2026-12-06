"""The review pipeline as an HTTP service, with every model call traced.

    POST /review    {"hand": "<hand history>", "model": "provider:model", "max_rounds": 2}
                    -> the report, plus a trace: per-call node, latency, tokens and cost
    GET  /reviews   recent requests (id, hand, model, wall time, cost, unresolved streets)
    GET  /reviews/{id}   one request with its full call trace
    GET  /metrics   totals and latency percentiles by model, over everything stored
    GET  /healthz

Requests and calls are stored in SQLite (HANDREVIEW_DB, default handreview.db). Model keys come from
the server's environment, never from the request; HANDREVIEW_MODELS (comma separated) is the
allowlist of specs a caller may pick, and the first one is the default.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import models
from .graph import review_hand
from .llm import LLM
from .parser import ParseError, parse_hand
from .trace import Tracer, _pct, summarize

SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL NOT NULL, hand_id TEXT, model TEXT NOT NULL,
  wall_seconds REAL NOT NULL, rounds INTEGER, unresolved TEXT, cost_usd REAL, ok INTEGER NOT NULL, report TEXT);
CREATE TABLE IF NOT EXISTS calls (
  review_id INTEGER NOT NULL REFERENCES reviews(id), node TEXT, model TEXT, seconds REAL,
  prompt_tokens INTEGER, completion_tokens INTEGER, cost_usd REAL, ok INTEGER, error TEXT);
"""


class ReviewRequest(BaseModel):
    hand: str = Field(min_length=1, max_length=20_000)
    model: str | None = None
    max_rounds: int = Field(default=2, ge=1, le=4)


def create_app(db_path: str | None = None, llm_factory: Callable[[str], LLM] = models.resolve,
               allowed: list[str] | None = None) -> FastAPI:
    db_path = db_path or os.environ.get("HANDREVIEW_DB", "handreview.db")
    allowed = allowed or [m.strip() for m in os.environ.get(
        "HANDREVIEW_MODELS", "anthropic:claude-sonnet-5-5").split(",") if m.strip()]
    lock = threading.Lock()

    def db() -> sqlite3.Connection:
        con = sqlite3.connect(db_path)
        con.row_factory = sqlite3.Row
        return con

    with closing(db()) as con:
        con.executescript(SCHEMA)

    app = FastAPI(title="poker-hand-reviewer", version="0.2.0", description=__doc__.split("\n")[0])

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True, "models": allowed}

    @app.post("/review")
    def review(req: ReviewRequest) -> dict:
        spec = req.model or allowed[0]
        if spec not in allowed:
            raise HTTPException(400, f"model {spec!r} is not enabled on this server; choose one of {allowed}")
        try:
            hand = parse_hand(req.hand)
        except ParseError as e:
            raise HTTPException(422, f"could not parse the hand: {e}") from e
        try:
            tracer = Tracer(llm_factory(spec), spec)
        except ValueError as e:  # e.g. the key for that provider is not set on the server
            raise HTTPException(503, str(e)) from e
        t0, report, error = time.perf_counter(), None, None
        try:
            report = review_hand(hand, tracer, max_rounds=req.max_rounds)
        except Exception as e:  # noqa: BLE001 - recorded with the trace, then reported
            error = f"{type(e).__name__}: {e}"[:300]
        wall = round(time.perf_counter() - t0, 4)
        trace = tracer.summary()
        with lock, closing(db()) as con, con:
            cur = con.execute(
                "INSERT INTO reviews (created, hand_id, model, wall_seconds, rounds, unresolved, cost_usd, ok, report)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (time.time(), hand.id, spec, wall, report and report["rounds"],
                 json.dumps(report["unresolved"]) if report else None, trace["cost_usd"], int(error is None),
                 json.dumps(report) if report else None))
            rid = cur.lastrowid
            con.executemany(
                "INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?)",
                [(rid, c.node, c.model, c.seconds, c.prompt_tokens, c.completion_tokens, c.cost_usd, int(c.ok), c.error)
                 for c in tracer.calls])
        if error:
            raise HTTPException(502, {"id": rid, "error": error, "trace": trace})
        return {"id": rid, "model": spec, "wall_seconds": wall, "report": report,
                "trace": {**trace, "calls": [asdict(c) for c in tracer.calls]}}

    @app.get("/reviews")
    def reviews(limit: int = 20) -> list[dict]:
        with closing(db()) as con:
            rows = con.execute("SELECT id, created, hand_id, model, wall_seconds, rounds, unresolved, cost_usd, ok"
                               " FROM reviews ORDER BY id DESC LIMIT ?", (max(1, min(limit, 200)),)).fetchall()
        return [{**dict(r), "unresolved": json.loads(r["unresolved"] or "[]"), "ok": bool(r["ok"])} for r in rows]

    @app.get("/reviews/{rid}")
    def one(rid: int) -> dict:
        with closing(db()) as con:
            r = con.execute("SELECT * FROM reviews WHERE id = ?", (rid,)).fetchone()
            calls = [dict(c) for c in con.execute("SELECT * FROM calls WHERE review_id = ?", (rid,))]
        if r is None:
            raise HTTPException(404, "no such review")
        for c in calls:
            c["ok"] = bool(c["ok"])
        return {**dict(r), "ok": bool(r["ok"]), "report": json.loads(r["report"] or "null"),
                "unresolved": json.loads(r["unresolved"] or "[]"), "trace": {**summarize(calls), "calls": calls}}

    @app.get("/metrics")
    def metrics() -> dict:
        with closing(db()) as con:
            revs = [dict(r) for r in con.execute("SELECT model, wall_seconds, cost_usd, ok, unresolved FROM reviews")]
            calls = [dict(c) for c in con.execute("SELECT * FROM calls")]
        out = {}
        for spec in sorted({r["model"] for r in revs}):
            mine = [r for r in revs if r["model"] == spec]
            mc = [{**c, "ok": bool(c["ok"])} for c in calls if c["model"] == spec]
            walls, costs = [r["wall_seconds"] for r in mine], [r["cost_usd"] for r in mine]
            out[spec] = {
                "reviews": len(mine), "failed_reviews": sum(not r["ok"] for r in mine),
                "reviews_with_unresolved_streets": sum(bool(json.loads(r["unresolved"] or "[]")) for r in mine),
                "p50_wall_seconds": _pct(walls, 0.5), "p95_wall_seconds": _pct(walls, 0.95),
                "cost_usd_per_review": None if any(c is None for c in costs) else round(sum(costs) / len(costs), 6),
                "calls_per_review": round(len(mc) / len(mine), 2), **summarize(mc),
            }
        return {"reviews": len(revs), "by_model": out}

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(create_app(), host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
