# poker-hand-reviewer

![ci](https://github.com/suryaj13/poker-hand-reviewer/actions/workflows/ci.yml/badge.svg)

**A multi-agent poker coach that doesn't trust itself.** Paste a hand history and a planner picks the streets worth reviewing. Reviewers analyze those streets in parallel, then a judge rejects lazy or inconsistent answers and sends them back with feedback. Anything still broken after the retry budget gets reported as unresolved instead of silently passing.

```
plan ──Send per street──> review_street (parallel) ──> judge ──┬─> finalize
                                 ^                              │
                                 └──── retry rejected streets ──┘  (≤ max_rounds)
```

## failure handling (the actual point)

| failure | what happens |
|---|---|
| LLM call hangs | per-call timeout, retry with exponential backoff |
| bad JSON / missing fields | retry, with the parse error fed back into the prompt |
| judge rejects a review (bad grade, "mistake" with no better line, empty reasoning) | that street alone is re-reviewed, with the judge's feedback |
| still failing after `max_rounds` | listed in `report.unresolved`, never silently dropped |
| planner fails | falls back to reviewing every street played |

Every one of these paths has a test in `tests/test_graph.py` that runs against a scripted fake LLM, so CI runs without API keys.

## quickstart

```bash
pip install -e ".[dev,anthropic]"
export ANTHROPIC_API_KEY=...
handreview data/hands/sample_1.txt
```

Parses PokerStars-style NLHE histories.

## evals (roadmap)

| metric | value |
|---|---|
| hands reviewed | _todo_ |
| judge rejection rate, round 1 | _todo_ |
| fixed on retry | _todo_ |
| agreement with solver/coach labels | _todo_ |

## roadmap

- [ ] 50-hand labeled set (grades from a solver or a human coach) + agreement metric
- [ ] RAG tool: pull strategy notes from [rag-eval-engine](https://github.com/suryaj13/rag-eval-engine) into reviews
- [ ] equity calculator tool so the reviewer stops guessing at numbers
- [ ] trace logging (per-node latency, retries, token cost)
- [ ] batch mode over a full session export

MIT licensed.
