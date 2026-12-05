![poker-hand-reviewer](assets/banner.png)

![ci](https://github.com/suryaj13/poker-hand-reviewer/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![langgraph](https://img.shields.io/badge/LangGraph-multi--agent-d2a8ff)
![license](https://img.shields.io/badge/license-MIT-3fb950)

### ▶ [try it live: paste a hand and watch the planner, reviewers and judge work](https://suryaj13.github.io/poker-hand-reviewer/)

Bring your own Anthropic key (it stays in your browser), or run the no-key demo.

**A multi-agent poker coach that doesn't trust itself.** Paste a hand history and a planner picks the streets worth reviewing. Reviewers analyze those streets in parallel, then a judge rejects lazy or inconsistent answers and sends them back with feedback. Anything still broken after the retry budget gets reported as unresolved instead of silently passing.

<p align="center"><img src="assets/pipeline.gif" width="720" alt="pipeline run"></p>

### input: a raw hand history, parsed

![hand replay](assets/hand_replay.png)

### a real run of the graph

Here the planner picks flop, turn and river. All three reviewers run in parallel. The judge rejects the river review ("mistake" with no better line) and the turn review (invalid grade), and sends just those two back with feedback. The river comes back fixed. The turn is still broken after `max_rounds=2`, so it lands in `report.unresolved` instead of quietly passing.

![retry trace](assets/retry_trace.png)

This is the compiled graph, exported with `get_graph().draw_mermaid()`:

```mermaid
graph LR;
    start([start]) --> plan(plan);
    plan -.->|Send, one per street| review_street(review_street);
    review_street --> judge(judge);
    judge -.->|rejected, rounds left| review_street;
    judge -.->|all ok or out of rounds| finalize(finalize);
    finalize --> e([end]);
```

## the reviewer gets computed facts, not vibes

LLMs are bad at poker math, so the pipeline doesn't ask them to do any. Before a street is reviewed, `equity.py` computes hero's made hand, draws and equity vs a random hand: exact enumeration on the turn and river, seeded Monte Carlo before that. Those numbers go straight into the prompt:

```
Computed: hero has high card + flush draw + open-ended straight draw; equity vs a random hand 62%. Use these numbers, don't guess.
```

Equity vs a random hand is too generous once villain shows strength, so `ranges.py` also infers villain's likely range from the action: villain's last preflop action (open, call, 3-bet, call vs 3-bet, 4-bet) picks a preset range, then each postflop bet, raise or call drops the combos that miss the board (no improvement, no draw). Only actions before hero's decision count. On `sample_2.txt` (hero's JJ vs a 3-bettor on Qd 8s 3h), the flop prompt becomes:

```
Computed: hero has one pair (Js); equity vs a random hand 76%; equity vs Reg's likely range (3-bet preflop, then bet flop, 25 combos) 30%. Use these numbers, don't guess.
```

The presets are hand-written, not solver output, and the postflop filter models no bluffs, so the range number leans pessimistic. The prompt says which range it assumed so the reviewer can weigh it. (Seed 0; exact on turn and river, 3,000-sample Monte Carlo before that.)

The 7-card evaluator is checked against brute-force best-of-5 on random hands. The browser app runs a JS port that has to match it exactly on 3,000 random hands (`tests/test_web_parity.py`).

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

Parses PokerStars-style NLHE histories. Three samples live in `data/hands/`.

The [web app](https://suryaj13.github.io/poker-hand-reviewer/) in `docs/` is a JS port of the parser and the graph: same prompts (except the villain-range equity, not ported yet), same judge rules, same retry and timeout handling. `tests/test_web_parity.py` checks it against the Python.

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
- [x] equity calculator + hand evaluator, so the reviewer stops guessing at numbers
- [ ] equity vs a range inferred from villain's actions (not just a random hand)
  - done in the Python pipeline (`ranges.py`: range notation parser, preflop presets by action, postflop narrowing, exact/MC equity vs range, fed into review prompts); the browser app still shows equity vs a random hand only, JS port pending
- [ ] trace logging (per-node latency, retries, token cost)
- [ ] batch mode over a full session export

Figures regenerate from real parser and graph runs: `pip install -e ".[dev,viz]" && python scripts/make_figures.py`. The trace uses the scripted LLM from the test suite, so no API key is needed.

MIT licensed.
