![poker-hand-reviewer](assets/banner.png)

![ci](https://github.com/suryaj13/poker-hand-reviewer/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![langgraph](https://img.shields.io/badge/LangGraph-multi--agent-d2a8ff)
![license](https://img.shields.io/badge/license-MIT-3fb950)

### ▶ [try it live: paste a hand and watch the planner, reviewers and judge work](https://suryaj13.github.io/poker-hand-reviewer/)

Pick a provider (Anthropic, OpenRouter, Groq, a free gateway or any OpenAI-compatible endpoint), or run the no-key demo. Keys stay in your browser.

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

The price comes next. `pot.py` replays the chips to each of hero's decisions on the street and adds a pot-math line: the pot, what it costs to continue, the equity a call needs, the effective stack and the SPR. For the river fold in `data/hands/sample_1.txt`:

```
Pot math: before hero folds: facing 30 to call into 58 (pot 88 after the call), a call needs 34% equity; effective stack 136 (SPR 2.3).
```

Antes and blinds are in the pot. A call for less than the bet is capped at hero's stack, and chips another player put in beyond what hero's whole stack can match are a side pot hero can't win, so they are left out of the pot a call plays for. The effective stack only counts opponents still in the hand. `tests/test_pot.py` checks every number against hand-worked chip counts on the sample hands, a tournament hand with antes and a three-way all-in with a short-stacked hero, and checks that the browser engine (`docs/engine.js`) prints the same lines.

Exact turn equity used to take half a second per call, which the service paid on every turn review. It now takes 0.026–0.031 s with identical results, from three changes: hero's hand depends only on the runout, so it is scored once per river card instead of once per (river, villain hand) pair; cards are parsed to (rank, suit) once per call instead of on every evaluation; and on a full five-card board at most one suit can make a flush (two hole cards of any other suit reach four at most), so a villain hand's score depends only on its two ranks and which of its cards are that suit, and each of those classes is scored once instead of all 990 hands. Win shares are counted in halves, so the sums are exact whatever the order. `tests/test_equity.py` checks `equity` for exact equality with the plain every-hand loop on 24 random rivers, 6 random turns and flush-heavy boards (five, four and three of a suit, rainbow, quads), and checks seeded Monte Carlo is unchanged; raising the flush threshold to four suited cards makes three of them fail. Interleaved runs of the old and new code, median of 3 calls each (`python scripts/bench_equity.py`, 2-vCPU Intel Xeon @ 2.3 GHz cloud container, Python 3.13):

| spot | before (s) | after (s) |
|---|---|---|
| hold'em turn, exact | 0.499–0.524 | 0.026–0.031 |
| hold'em river, exact | 0.012–0.013 | 0.001 |
| hold'em flop, 3,000 deals | 0.039–0.040 | 0.032–0.034 |
| hold'em preflop, 3,000 deals | 0.046–0.056 | 0.034–0.035 |

Omaha (its own lookup-table path, below) is unchanged at 0.045–0.054 s for 1,500 deals. The browser app's JS port (`docs/engine.js`) does the same grouping, so the turn bar no longer blocks the page: warm turn equity in Node 22 went from 97–137 ms to 6.7–10.2 ms (median of 5 calls, after a warm-up spot, two interleaved runs), and `tests/test_web_parity.py` still requires it to equal the Python to 1e-12 on every sample hand plus the flush-heavy boards.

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

Parses PokerStars-style hold'em histories, cash and tournament: amounts with thousands separators (`1,000/2,000`, `45,210 in chips`) and antes (recorded as `antes`, dead money outside the street bets). Three samples live in `data/hands/`.

**4-card Omaha (PLO) works too**, with its own math. The game comes from the header (`Omaha Pot Limit`), and since an Omaha hand is exactly two hole cards plus exactly three board cards, `equity.py` scores the best of those 60 five-card hands: four hearts in hand with one on the board is not a flush, and the ace of hearts on a four-heart board is not the nut flush. Draws count only two-hole-card hands (an Omaha flush draw needs two of the suit in hand, and one connecting board card is no straight draw at all), with wraps named as such. Equity vs a random 4-card hand is seeded Monte Carlo over 6,000 deals (standard error under 0.7 points), cached per spot so a judge retry doesn't redo it. Each player has 60 five-card hands per deal, so the five-card values come from lookup tables keyed by sorted ranks (6,175 non-flush, 1,287 flush entries, built once in 0.06 s from `evaluate7` itself): 1,500 deals went from 1.03–1.05 s to 0.054–0.059 s with identical results (same seed, same deals), and 6,000 deals take 0.22–0.23 s (median of 3 per street, 2-vCPU Intel Xeon @ 2.1 GHz cloud container, Python 3.13; `python scripts/bench_equity.py`). Games this math would get wrong (Hi/Lo, 5- and 6-card Omaha, stud, draw) are refused with a parse error instead of reviewed with hold'em numbers, and so is a hand whose hole-card count doesn't match its game. The web app reviews hold'em only and says so when it is given an Omaha hand.

The [web app](https://suryaj13.github.io/poker-hand-reviewer/) in `docs/` is a JS port of the parser and the graph: same prompts, same judge rules, same retry and timeout handling. `tests/test_web_parity.py` checks it against the Python.

## benchmark: can a model catch a bluff?

Reviewing a hand well means knowing when a call is right. So the repo ships a benchmark that asks exactly that, with an exact answer key.

`bench/spots.json` holds **200 river spots** where hero faces a bet and must call or fold. The opponent is one of the five archetype bots from [max-exploit](https://github.com/suryaj13/max-exploit) (Nit, Calling Station, TAG, Maniac, Balanced). Each bot is an explicit policy, so its range at the decision is exact Bayes over every action it took, and EV(call) is exact too. The set is balanced per opponent, 20 spots where calling is right and 20 where folding is, so "always call" scores 50%. Coin-flip spots (under 0.5bb either way) are left out.

A model sees the hand and answers call or fold. The score is how many big blinds it gives up per decision against the exact answer. Three prompt conditions separate what the model knows from what the pipeline hands it: `history` (the hand and the price), `facts` (plus the made hand, equity vs a random hand and the equity the price needs, which the review pipeline already computes), and `read` (plus one line on how this opponent plays).

The baselines need no model: always call, always fold, a coin, pot odds against a random hand, and each of the five bots sitting in hero's seat.

<!-- benchmark:start -->
| player | correct | bb lost per decision (95% CI) | calls | notes |
|---|---|---|---|---|
| oracle (exact range) | 100.0% | 0.00 (0.00 to 0.00) | 50% | baseline |
| bot: nit | 75.6% | 3.75 (2.46 to 5.16) | 40% | baseline |
| bot: tag | 71.4% | 3.99 (2.70 to 5.45) | 49% | baseline |
| bot: balanced | 64.5% | 4.32 (3.09 to 5.77) | 66% | baseline |
| bot: maniac | 65.4% | 4.83 (3.61 to 6.20) | 66% | baseline |
| pot odds vs a random hand | 60.0% | 5.35 (4.11 to 6.73) | 88% | baseline |
| bot: station | 61.2% | 5.43 (4.20 to 6.76) | 81% | baseline |
| always call | 50.0% | 6.69 (5.38 to 8.10) | 100% | baseline |
| coin flip | 50.0% | 10.97 (8.97 to 13.08) | 50% | baseline |
| always fold | 50.0% | 15.25 (11.01 to 19.89) | 0% | baseline |

No model has been run yet. Only the baselines are real numbers so far.
<!-- benchmark:end -->

```bash
handreview-bench baselines                                    # no model, no key
handreview-bench run --models llm7:gpt-4.1-nano-2025-04-14 --rpm 20   # free key from dash.llm7.io in LLM7_API_KEY
handreview-bench run --models openrouter:meta-llama/llama-3.3-70b-instruct:free groq:llama-3.3-70b-versatile
handreview-bench report                                       # rewrites the table above and docs/benchmark.json
```

Runs are resumable (every decision is appended to `bench/results/*.jsonl`), an answer that never parses is scored as the wrong play and counted, and the **benchmark** workflow runs the whole thing in GitHub Actions and commits the results. Regenerate the spots with `node bench/make_spots.mjs` (seeded, about four minutes).

Limits: river call-or-fold only, heads-up, against scripted bots rather than people, and one prompt per spot at temperature 0. It measures bluff-catching against known player types, not poker in general.

### grading the reviewer's written verdicts

A coach doesn't make the decision, it judges one. `handreview-verdicts` turns each of the 200 spots into two review cases, hero called and hero folded, and asks for a review in the street reviewer's own schema (`grade`, `reason`, `better_line`). A verdict is right when it grades the right play `good`/`ok` and the wrong play `mistake`/`blunder`; for a flagged mistake it also checks that `better_line` names the other action. Every spot appears once as a right play and once as a wrong one, so approving everything and flagging everything both score exactly 50%.

No-model reviewers on the 400 cases (deterministic, computed on CPU with `handreview-verdicts baselines`):

| reviewer | verdicts right | stake-weighted | right plays flagged | wrong plays approved |
|---|---|---|---|---|
| oracle (exact range) | 100.0% | 100.0% | 0% | 0% |
| pot odds vs a random hand | 60.0% | 75.6% | 40% | 40% |
| approve everything | 50.0% | 50.0% | 0% | 100% |
| flag everything | 50.0% | 50.0% | 100% | 0% |

"Stake-weighted" weights each case by the big blinds at stake (|EV(call)|). The score also counts contradictory spots (both the call and the fold approved, or both flagged). No model has been run through it yet.

```bash
handreview-verdicts baselines
handreview-verdicts run --models groq:llama-3.3-70b-versatile --condition facts   # resumable, rows in bench/results/verdicts/
handreview-verdicts run --models groq:llama-3.3-70b-versatile --pipeline          # the full LangGraph pipeline instead
```

**Grading the whole pipeline, not one call.** `--pipeline` writes each case as a PokerStars hand history (blinds 0.5/1, so chips are big blinds) ending with hero's call or fold, and runs it through the same graph the CLI and service use: the planner picks streets, reviewers run in parallel, the judge sends bad reviews back. The river review is graded with the same rules. If the planner skips the river, or the judge still rejects it after the last round, the case has no verdict and counts as wrong, because that is a coach that missed the decision. The history is checked to add up before anything runs: parsed back, the pot before hero's decision and the price to call must equal the spot's, and all 400 histories pass (`tests/test_verdicts.py`). The pipeline sees what it sees in production, the history plus its own equity against a random hand; it gets neither the break-even equity that `facts` adds nor the villain read that `read` adds, so its information sits between the single-call `history` and `facts` conditions. It is tested with a scripted model (honest reviews, a planner that skips the river, a judge retry); no real model has been run through it yet.

## run it as a service, with every model call traced

```bash
pip install -e ".[serve]"
HANDREVIEW_MODELS=llm7:gpt-4.1-nano-2025-04-14,anthropic:claude-sonnet-5-5 handreview-serve   # or: docker build -t handreview . && docker run -p 8000:8000 handreview
curl -s localhost:8000/review -H 'content-type: application/json' \
     -d "$(jq -Rs '{hand: .}' data/hands/sample_1.txt)"
```

| endpoint | what it returns |
|---|---|
| `POST /review` | the report, plus a trace: one row per model call with its node (`plan`, `review:flop`, ...), seconds, tokens and cost |
| `GET /reviews`, `GET /reviews/{id}` | stored requests and their full call traces (SQLite) |
| `GET /metrics` | per model: reviews, failures, reviews that ended with unresolved streets, p50/p95 wall time, calls and tokens per review, cost per review |
| `GET /healthz`, `/docs` | liveness and the OpenAPI page |

Keys live in the server's environment and never come from the request; `HANDREVIEW_MODELS` is the allowlist a caller may choose from. A provider error on one street is one failed attempt for that street (retried, then reported as unresolved), not a failed request.

**Cost is never guessed.** Free and local providers cost zero. For anything else, set `HANDREVIEW_PRICES='{"anthropic:claude-sonnet-5-5": [3.0, 15.0]}'` (dollars per million input and output tokens); without a price the trace reports `cost_usd: null`.

There is no hosted instance; this runs wherever you start it.

## review a whole session

```bash
handreview-batch data/sessions/sample_session.txt --model llm7:gpt-4.1-nano-2025-04-14 \
    --out reviews.jsonl --summary summary.json --concurrency 4
```

Splits a PokerStars session export into hands (dropping each `*** SUMMARY ***` block), skips hands where hero never checked, called, bet or raised (preflop folds and walks are most of a real session and would be most of the bill; `--all` reviews them anyway), and reviews the rest a few at a time, each hand with its own trace. A hand that won't parse or whose review raises becomes one error row; the rest of the session still runs. Every hand is appended to `reviews.jsonl` as it finishes, so after a crash `--resume` copies the reviewed hands over and sends only the missing ones to the model.

The summary has hands by status (`reviewed`, `skipped`, `duplicate`, `parse_error`, `review_error`, `resumed`), street grades, the worst spots (blunders first, with the better line), and the merged call trace: calls, tokens, latency percentiles and cost (null unless every call has a price, same rule as the service). `data/sessions/sample_session.txt` is a synthetic five-hand export covering each case.

## model selection

One `provider:model` string picks the adapter, the endpoint and the key, in the CLI, the benchmark and the web app:

| spec | key |
|---|---|
| `anthropic:claude-sonnet-5-5` | `ANTHROPIC_API_KEY` |
| `openrouter:<id>` (ids ending in `:free` cost nothing) | `OPENROUTER_API_KEY` |
| `groq:<id>`, `gemini:<id>`, `openai:<id>` | `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY` |
| `cerebras:<id>` | `CEREBRAS_API_KEY` (free tier) |
| `mistral:<id>` | `MISTRAL_API_KEY` (free tier) |
| `nvidia:<id>` | `NVIDIA_API_KEY` (free development tier) |
| `llm7:<id>` | `LLM7_API_KEY` (free key from dash.llm7.io) |
| `ollama:<id>` | none (local) |
| `custom:<id>` | `HANDREVIEW_BASE_URL`, optional `HANDREVIEW_API_KEY` |

```bash
handreview data/hands/sample_1.txt --model openrouter:meta-llama/llama-3.3-70b-instruct:free
handreview-bench models llm7        # what a provider serves right now
```

Everything except Anthropic goes through one dependency-free OpenAI-compatible adapter (`llm.py`) that retries 429s and 5xx with backoff and counts calls and tokens.

## roadmap

- [x] a labelled benchmark with an exact answer key (200 river spots graded by max-exploit's range reader)
- [x] model selection across providers, including free ones
- [ ] grade the reviewer's written verdicts against the same answer key (today the benchmark scores the call-or-fold decision)
  - done: `handreview-verdicts` grades call/fold reviews of all 200 spots (verdict, better line, contradictions) with no-model baselines; `--pipeline` grades verdicts from the full LangGraph pipeline on each spot's hand history; still to do: a real model run (single call and pipeline)
- [ ] RAG tool: pull strategy notes from [rag-eval-engine](https://github.com/suryaj13/rag-eval-engine) into reviews
- [x] equity calculator + hand evaluator, so the reviewer stops guessing at numbers
- [x] pot math at every hero decision (pot, price, equity a call needs with side pots, effective stack, SPR) in the review prompts, Python and browser
- [ ] equity vs a range inferred from villain's actions (not just a random hand)
- [x] trace logging (per-node latency, tokens, cost) and an HTTP service around the pipeline
- [x] batch mode over a full session export
- [x] 4-card Omaha (PLO): parser, two-hole-card evaluator, Omaha draws and equity in the review prompts (CLI, service, batch; the web app refuses Omaha instead of using hold'em math)

Figures regenerate from real parser and graph runs: `pip install -e ".[dev,viz]" && python scripts/make_figures.py`. The trace uses the scripted LLM from the test suite, so no API key is needed.

MIT licensed.
