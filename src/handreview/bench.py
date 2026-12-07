"""Bluff-catching benchmark: does a model call or fold correctly on the river?

`bench/spots.json` holds 200 river spots against max-exploit's five archetype bots. Each bot is an
explicit policy, so its range at the decision is exact and so is EV(call); EV(fold) is 0. A model
sees the hand and answers call or fold. We report accuracy and the big blinds it gives up per
decision, next to baselines that need no model: always call, always fold, a coin, pot odds against a
random hand, and each of the five bots sitting in hero's seat.

Three prompt conditions separate what the model knows from what the pipeline hands it:
    history   the hand history and the price, nothing else
    facts     + hero's made hand, equity vs a random hand and the equity the price needs
              (what the review pipeline already computes)
    read      + a one-line description of how this opponent plays
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

from .llm import LLM, LLMError, call_json

ROOT = Path(__file__).resolve().parents[2]
SPOTS = ROOT / "bench" / "spots.json"
RESULTS = ROOT / "bench" / "results"
CONDITIONS = ("history", "facts", "read")
# "coach" is "read" plus notes retrieved from the heuristics library. It is not in the default set.
ALL_CONDITIONS = (*CONDITIONS, "coach")
START, END = "<!-- benchmark:start -->", "<!-- benchmark:end -->"


def load_spots(path: Path = SPOTS) -> list[dict]:
    return json.loads(path.read_text())["spots"]


def prompt(spot: dict, condition: str) -> str:
    lines = [
        "You are playing heads-up no-limit hold'em, 100 big blinds deep. Decide the river.",
        f"You are the {spot['hero_position']}. Your hand: {' '.join(spot['hero'])}.",
        f"Board: {' '.join(spot['board'])}.",
        "Action (amounts are street totals in big blinds):",
    ]
    lines += [f"  {street}: {', '.join(acts)}" for street, acts in spot["streets"].items() if acts]
    lines.append(f"The pot is now {spot['pot_bb']:g}bb including the villain's bet, and it costs you "
                 f"{spot['to_call_bb']:g}bb to call.")
    if condition in ("facts", "read", "coach"):
        lines.append(f"Computed: you hold {spot['made_hand']}; your equity against a random hand is "
                     f"{spot['equity_vs_random']:.0%}; to break even on a call you need "
                     f"{spot['need_equity']:.0%} against the hands the villain actually bets.")
    if condition in ("read", "coach"):
        lines.append(f"Read on the villain: {spot['villain_name']} ({spot['villain_style']}).")
    if condition == "coach":
        from . import heuristics

        notes = heuristics.coach_notes(spot, heuristics.load_library(), heuristics.load_measured())
        if notes:
            lines.append("Coaching notes retrieved for this spot. A record in brackets is how the rule did on "
                         "separate practice spots against these opponents:")
            lines += notes
    lines.append('Answer with JSON only: {"action": "call" or "fold", "reason": "one sentence"}')
    return "\n".join(lines)


def decide(llm: LLM, spot: dict, condition: str, timeout_s: float = 90.0) -> tuple[str | None, str]:
    """Returns (action or None if the model never gave a usable answer, detail)."""
    try:
        data = call_json(llm, prompt(spot, condition), {"action"}, retries=1, timeout_s=timeout_s)
    except (LLMError, RuntimeError) as e:
        return None, str(e)[:200]
    action = str(data["action"]).strip().lower()
    return (action, str(data.get("reason", ""))[:300]) if action in ("call", "fold") else (None, f"bad action {action!r}")


def ev_loss(spot: dict, action: str | None) -> float:
    """Big blinds given up versus the right play. No usable answer counts as the wrong play."""
    return 0.0 if action == spot["best"] else abs(spot["ev_call_bb"])


def summarize(spots: list[dict], p_call: list[float], seed: int = 0, boots: int = 2000) -> dict:
    """Score a (possibly mixed) strategy given P(call) per spot, with a bootstrap 95% CI on EV loss."""
    acc = [p if s["best"] == "call" else 1 - p for s, p in zip(spots, p_call, strict=True)]
    loss = [(1 - a) * abs(s["ev_call_bb"]) for s, a in zip(spots, acc, strict=True)]
    rng, n = random.Random(seed), len(spots)
    means = sorted(statistics.fmean(loss[rng.randrange(n)] for _ in range(n)) for _ in range(boots))
    by = {}
    for v in sorted({s["villain"] for s in spots}):
        idx = [i for i, s in enumerate(spots) if s["villain"] == v]
        by[v] = {"accuracy": round(statistics.fmean(acc[i] for i in idx), 4),
                 "ev_loss_bb": round(statistics.fmean(loss[i] for i in idx), 4)}
    return {"n": n, "accuracy": round(statistics.fmean(acc), 4), "ev_loss_bb": round(statistics.fmean(loss), 4),
            "ev_loss_ci95": [round(means[int(0.025 * boots)], 4), round(means[int(0.975 * boots) - 1], 4)],
            "call_rate": round(statistics.fmean(p_call), 4), "by_villain": by}


def baselines(spots: list[dict]) -> dict[str, dict]:
    out = {
        "oracle (exact range)": summarize(spots, [1.0 if s["best"] == "call" else 0.0 for s in spots]),
        "pot odds vs a random hand": summarize(spots, [float(s["equity_vs_random"] >= s["need_equity"]) for s in spots]),
        "always call": summarize(spots, [1.0] * len(spots)),
        "always fold": summarize(spots, [0.0] * len(spots)),
        "coin flip": summarize(spots, [0.5] * len(spots)),
    }
    for bot in spots[0]["bots"]:
        out[f"bot: {bot}"] = summarize(spots, [s["bots"][bot] for s in spots])
    return out


def refused(detail: str) -> bool:
    """The provider turned the request away (bad or missing key), so no later call can succeed."""
    return "HTTP 401" in detail or "HTTP 403" in detail


def out_of_quota(detail: str) -> bool:
    """Still rate limited after the adapter's own retries: the day's free allowance is used up."""
    return "HTTP 429" in detail


def run_model(spec: str, llm: LLM, spots: list[dict], conditions=CONDITIONS, rpm: float = 0.0, max_calls: int = 0,
              out_dir: Path = RESULTS, sleep: Callable[[float], None] = time.sleep,
              clock: Callable[[], float] = time.monotonic, log=print) -> dict:
    """Run one model over every spot and condition. Decisions are appended to a .jsonl as they come
    in, so an interrupted run resumes instead of starting over."""
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = "".join(c if c.isalnum() else "-" for c in spec).strip("-")
    log_path = out_dir / f"{slug}.jsonl"
    done: dict[tuple[str, str], dict] = {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            row = json.loads(line)
            if row["action"] is None and (refused(row["detail"]) or out_of_quota(row["detail"])):
                continue  # never an answer from the model; ask again
            done[(row["condition"], row["spot"])] = row
    gap, last, asked, stopped = (60.0 / rpm if rpm else 0.0), None, 0, ""
    with log_path.open("a") as f:
        for cond in conditions:
            for i, spot in enumerate(spots):
                if stopped or (cond, spot["id"]) in done:
                    continue
                if max_calls and asked >= max_calls:
                    stopped = f"reached the {max_calls}-question budget for this run"
                    continue
                asked += 1
                if last is not None and gap and clock() - last < gap:
                    sleep(gap - (clock() - last))
                last = clock()
                action, detail = decide(llm, spot, cond)
                if action is None and refused(detail):
                    # stop here: scoring 600 refusals as 600 wrong answers would be a made-up result
                    raise RuntimeError(f"{spec}: the provider refused the request, nothing was scored ({detail})")
                if action is None and out_of_quota(detail):
                    stopped = "rate limited after retries (daily allowance used up?)"
                    continue
                row = {"condition": cond, "spot": spot["id"], "action": action, "detail": detail,
                       "seconds": round(clock() - last, 3)}
                done[(cond, spot["id"])] = row
                f.write(json.dumps(row) + "\n")
                f.flush()
                if (i + 1) % 25 == 0:
                    log(f"{spec} [{cond}] {i + 1}/{len(spots)}")
    if stopped:
        log(f"{spec}: stopped early, {stopped}; {len(done)}/{len(spots) * len(conditions)} answered so far, rerun to continue")
    result = {"model": spec, "conditions": {}, "usage": getattr(llm, "usage", None)}
    for cond in conditions:
        rows = [done[(cond, s["id"])] for s in spots if (cond, s["id"]) in done]
        if len(rows) < len(spots):
            continue
        # no usable answer is scored as the wrong action
        p = [float(r["action"] == "call") if r["action"] else float(s["best"] != "call")
             for r, s in zip(rows, spots, strict=True)]
        summary = summarize(spots, p)
        summary["no_answer"] = sum(r["action"] is None for r in rows)
        summary["median_seconds"] = round(statistics.median(r["seconds"] for r in rows), 2)
        result["conditions"][cond] = summary
    (out_dir / f"{slug}.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def report(spots: list[dict], out_dir: Path = RESULTS) -> str:
    """Markdown leaderboard from whatever result files exist, baselines included."""
    rows: list[tuple[float, str]] = []
    def fmt(name: str, s: dict, extra: str = "") -> tuple[float, str]:
        ci = f"{s['ev_loss_ci95'][0]:.2f} to {s['ev_loss_ci95'][1]:.2f}"
        return s["ev_loss_bb"], (f"| {name} | {s['accuracy']:.1%} | {s['ev_loss_bb']:.2f} ({ci}) "
                                 f"| {s['call_rate']:.0%} | {extra} |")

    for name, s in baselines(spots).items():
        rows.append(fmt(name, s, "baseline"))
    models = 0
    for path in sorted(out_dir.glob("*.json")) if out_dir.exists() else []:
        res = json.loads(path.read_text())
        for cond, s in res.get("conditions", {}).items():
            models += 1
            extra = res.get("note") or (
                f"{s['median_seconds']:g}s median" + (f", {s['no_answer']} unanswered" if s["no_answer"] else ""))
            rows.append(fmt(f"**{res['model']}** ({cond})", s, extra))
    site = {"spots": len(spots), "baselines": baselines(spots), "models": [
        json.loads(p.read_text()) for p in (sorted(out_dir.glob("*.json")) if out_dir.exists() else [])]}
    if out_dir == RESULTS:  # the web page draws its leaderboard from this copy
        (ROOT / "docs" / "benchmark.json").write_text(json.dumps(site, indent=1) + "\n")
    head = "| player | correct | bb lost per decision (95% CI) | calls | notes |\n|---|---|---|---|---|\n"
    body = "\n".join(r for _, r in sorted(rows, key=lambda x: x[0]))
    note = "" if models else "\n\nNo model has been run yet. Only the baselines are real numbers so far."
    return f"{head}{body}{note}"


def update_readme(table: str, readme: Path = ROOT / "README.md") -> bool:
    text = readme.read_text()
    if START not in text or END not in text:
        return False
    a, b = text.index(START) + len(START), text.index(END)
    readme.write_text(f"{text[:a]}\n{table}\n{text[b:]}")
    return True


def main(argv: list[str] | None = None) -> None:
    from . import models

    p = argparse.ArgumentParser(prog="handreview-bench", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run models over the spot set")
    r.add_argument("--models", nargs="+", required=True,
                   help="provider:model specs, or auto:PROVIDER:N[:TEXT] to take N chat models (whose id contains TEXT) from its listing")
    r.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=ALL_CONDITIONS)
    r.add_argument("--limit", type=int, default=0, help="only the first N spots per opponent type (smoke test)")
    r.add_argument("--rpm", type=float, default=0.0, help="requests per minute cap, 0 = none")
    r.add_argument("--max-calls", type=int, default=0,
                   help="ask each model at most N new questions this run (to stay under a daily free allowance)")
    sub.add_parser("report", help="print the leaderboard and update README.md between its markers")
    sub.add_parser("baselines", help="print the no-model baselines as JSON")
    m = sub.add_parser("models", help="list a provider's model ids")
    m.add_argument("provider")
    args = p.parse_args(argv)

    spots = load_spots()
    if args.cmd == "models":
        print("\n".join(models.list_models(args.provider)))
    elif args.cmd == "baselines":
        print(json.dumps(baselines(spots), indent=1))
    elif args.cmd == "report":
        table = report(spots)
        print(table)
        print("\nREADME.md updated" if update_readme(table) else "\n(README.md has no benchmark markers)", file=sys.stderr)
    else:
        if args.limit:
            seen: dict[str, int] = {}
            spots = [s for s in spots if (seen.__setitem__(s["villain"], seen.get(s["villain"], 0) + 1) or seen[s["villain"]] <= args.limit)]
        specs: list[str] = []
        for spec in args.models:
            if spec.startswith("auto:"):
                _, provider, n, *text = spec.split(":", 3)
                found = models.auto(provider, int(n), only=text[0] if text else "")
                if not found:
                    print(f"{spec}: no matching model in the provider's listing", file=sys.stderr)
                specs += found
            else:
                specs.append(spec)
        failed = []
        for spec in specs:
            try:
                res = run_model(spec, models.resolve(spec), spots, args.conditions, args.rpm, args.max_calls)
            except Exception as e:  # noqa: BLE001 - one bad model must not sink the others
                failed.append(spec)
                print(f"{spec}: {e}", file=sys.stderr)
                continue
            for cond, s in res["conditions"].items():
                print(f"{spec} [{cond}] correct {s['accuracy']:.1%}, {s['ev_loss_bb']:.2f} bb lost per decision")
        if failed and len(failed) == len(specs):
            sys.exit(f"every model failed: {failed}")


if __name__ == "__main__":
    main()
