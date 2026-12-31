"""Per-call tracing: which node made each model call, how long it took, what it cost.

Wrap any LLM in a `Tracer` and every call is recorded with its node (plan, review:flop, ...),
latency, token counts and dollar cost. Cost needs a price, and prices change, so none are baked in
except zero for free and local providers: set HANDREVIEW_PRICES to JSON like
    {"anthropic:claude-sonnet-5-5": [3.0, 15.0]}        # dollars per million input, output tokens
and anything without a price is reported with cost null rather than guessed.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from .llm import LLM

FREE_PROVIDERS = ("llm7", "ollama")


def price_for(spec: str, table: dict | None = None) -> tuple[float, float] | None:
    """(input, output) dollars per million tokens for a provider:model spec, or None if unknown."""
    if table is None:
        table = json.loads(os.environ.get("HANDREVIEW_PRICES") or "{}")
    if spec in table:
        return tuple(table[spec])
    provider = spec.partition(":")[0]
    if provider in FREE_PROVIDERS or spec.endswith(":free"):
        return (0.0, 0.0)
    return None


def node_of(prompt: str) -> str:
    """Which graph node sent this prompt (the prompts are fixed strings in graph.py)."""
    if prompt.startswith("You are a poker coach"):
        return "plan"
    m = re.match(r"Review hero's play on the (\w+) only", prompt)
    return f"review:{m.group(1)}" if m else "other"


@dataclass
class Call:
    node: str
    model: str
    seconds: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float | None
    ok: bool
    error: str | None = None


class Tracer:
    """An LLM that records every call it forwards. Safe to share across the graph's parallel reviewers."""

    def __init__(self, llm: LLM, spec: str, prices: dict | None = None,
                 clock: Callable[[], float] = time.perf_counter):
        self.llm, self.spec, self.calls, self._clock = llm, spec, [], clock
        self._price, self._lock = price_for(spec, prices), threading.Lock()

    def __call__(self, prompt: str) -> str:
        t0, usage, error = self._clock(), {}, None
        try:
            if hasattr(self.llm, "complete"):
                text, usage = self.llm.complete(prompt)
            else:
                text = self.llm(prompt)
            return text
        except Exception as e:
            error = f"{type(e).__name__}: {e}"[:300]
            raise
        finally:
            pt, ct = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            cost = None if self._price is None else (pt * self._price[0] + ct * self._price[1]) / 1e6
            with self._lock:
                self.calls.append(Call(node_of(prompt), self.spec, round(self._clock() - t0, 4), pt, ct,
                                       cost, error is None, error))

    def summary(self) -> dict:
        return summarize([asdict(c) for c in self.calls])


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 4) if xs else 0.0


def summarize(calls: list[dict]) -> dict:
    """Totals and latency percentiles over a list of call rows; cost is null if any call has no price."""
    costs = [c["cost_usd"] for c in calls]
    by_node: dict[str, dict] = {}
    for c in calls:
        n = by_node.setdefault(c["node"].split(":")[0], {"calls": 0, "seconds": 0.0})
        n["calls"] += 1
        n["seconds"] = round(n["seconds"] + c["seconds"], 4)
    return {
        "calls": len(calls),
        "failed_calls": sum(not c["ok"] for c in calls),
        "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
        "completion_tokens": sum(c["completion_tokens"] for c in calls),
        "cost_usd": None if any(x is None for x in costs) else round(sum(costs), 6),
        "model_seconds": round(sum(c["seconds"] for c in calls), 4),
        "p50_call_seconds": round(statistics.median(c["seconds"] for c in calls), 4) if calls else 0.0,
        "p95_call_seconds": _pct([c["seconds"] for c in calls], 0.95),
        "by_node": by_node,
    }
