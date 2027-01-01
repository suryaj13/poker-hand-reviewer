"""Grade the reviewer's written verdicts against the benchmark's answer key.

The bluff-catching benchmark (bench.py) asks a model to *make* the river decision. A coach has a
different job: hero already acted, and the review has to say whether that was right. This module
turns every benchmark spot into two review cases, one where hero called and one where hero folded,
asks for a review in the same shape the pipeline's street reviewer returns (grade, reason,
better_line), and checks the written verdict against the exact answer:

    hero's action == best  ->  a correct review grades it "good" or "ok"         (approve)
    hero's action != best  ->  a correct review grades it "mistake" or "blunder" (flag)
                               and its better_line names the other action

Because each spot appears once as a right play and once as a wrong one, a reviewer that approves
whatever hero did scores exactly 50%, and so does one that flags everything. Mistakes are weighted
by the big blinds at stake (|EV(call)|), so missing a 10bb punt costs more than a 0.6bb one.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

from . import bench
from .graph import GRADES, REVIEW_KEYS, review_hand
from .llm import LLM, LLMError, call_json
from .parser import STREETS, parse_hand

APPROVE, FLAG = frozenset({"good", "ok"}), frozenset({"mistake", "blunder"})
ACTIONS = ("call", "fold")
RESULTS = bench.ROOT / "bench" / "results" / "verdicts"


def cases(spots: list[dict]) -> list[tuple[dict, str]]:
    """Every spot twice: hero called, hero folded. Half the cases are right plays by construction."""
    return [(s, a) for s in spots for a in ACTIONS]


def review_prompt(spot: dict, hero_action: str, condition: str = "facts") -> str:
    """The benchmark's description of the spot (same information per condition), then hero's
    actual choice and the street reviewer's answer schema."""
    if hero_action not in ACTIONS:
        raise ValueError(f"hero_action must be call or fold, not {hero_action!r}")
    situation = bench.prompt(spot, condition).split("\n")[1:-1]  # drop "decide" intro and answer line
    return "\n".join([
        ("You are a poker coach reviewing hero's river decision in heads-up no-limit hold'em, "
         "100 big blinds deep. The spot as hero saw it (\"you\" is hero):"),
        *situation,
        f"Hero chose to {hero_action}.",
        (f"Review hero's river decision only. grade must be one of {sorted(GRADES)}; "
         "if it was a mistake, better_line says what hero should have done."),
        'Return JSON: {"street", "hero_action", "grade", "reason", "better_line"}',
    ])


def verdict(review: dict) -> str | None:
    """'approve', 'flag', or None when the grade is not one of the four allowed."""
    grade = str(review.get("grade", "")).strip().lower()
    return "approve" if grade in APPROVE else "flag" if grade in FLAG else None


def named_action(text: str) -> str | None:
    """Which of call/fold a better_line recommends: the only one it mentions, else None."""
    words = set(re.findall(r"[a-z]+", str(text).lower()))
    said = [a for a in ACTIONS if {a, a + "s", a + "ing", a + "ed"} & words]
    return said[0] if len(said) == 1 else None


def grade_review(spot: dict, hero_action: str, review: dict | None) -> dict:
    """Score one written review. No review, or one with an invalid grade, counts as wrong."""
    right_play = hero_action == spot["best"]
    v = verdict(review) if review else None
    row = {"spot": spot["id"], "hero_action": hero_action, "right_play": right_play, "verdict": v,
           "stake_bb": abs(spot["ev_call_bb"]),
           "verdict_ok": v == ("approve" if right_play else "flag")}
    if not right_play and v == "flag":
        row["line_ok"] = named_action(review.get("better_line", "")) == spot["best"]
    return row


def review_case(llm: LLM, spot: dict, hero_action: str, condition: str = "facts",
                timeout_s: float = 90.0) -> tuple[dict | None, str]:
    """Ask `llm` for a review. Returns (review or None, detail). A grade outside GRADES gets one
    retry with the reason fed back, the same rule the pipeline's judge enforces."""
    text = review_prompt(spot, hero_action, condition)
    for attempt in range(2):
        try:
            review = call_json(llm, text, REVIEW_KEYS, retries=1, timeout_s=timeout_s)
        except (LLMError, RuntimeError) as e:
            return None, str(e)[:200]
        if verdict(review) is not None:
            return review, ""
        if attempt == 0:
            text += f"\n\nYour last answer used grade {review.get('grade')!r}, which is not in {sorted(GRADES)}."
    return None, f"bad grade {review.get('grade')!r}"


def score(rows: list[dict]) -> dict:
    """Accuracy, stake-weighted accuracy, how often right plays get flagged (false alarms) and
    wrong plays get approved (misses), and whether flagged mistakes name the right line."""
    if not rows:
        raise ValueError("no graded reviews to score")
    right = [r for r in rows if r["right_play"]]
    wrong = [r for r in rows if not r["right_play"]]
    flagged = [r for r in wrong if "line_ok" in r]
    stake = sum(r["stake_bb"] for r in rows)
    by_spot: dict[str, list[str | None]] = {}
    for r in rows:
        by_spot.setdefault(r["spot"], []).append(r["verdict"])
    pairs = [v for v in by_spot.values() if len(v) == 2]
    return {
        "n": len(rows),
        "accuracy": round(statistics.fmean(r["verdict_ok"] for r in rows), 4),
        "stake_weighted_accuracy": round(sum(r["stake_bb"] * r["verdict_ok"] for r in rows) / stake, 4),
        "false_alarm_rate": round(statistics.fmean(not r["verdict_ok"] for r in right), 4) if right else None,
        "miss_rate": round(statistics.fmean(not r["verdict_ok"] for r in wrong), 4) if wrong else None,
        "better_line_ok": round(statistics.fmean(r["line_ok"] for r in flagged), 4) if flagged else None,
        # a reviewer that approves (or flags) both the call and the fold of one spot contradicts itself
        "contradictory_spots": sum(1 for v in pairs if v[0] == v[1] and v[0] is not None),
        "no_verdict": sum(r["verdict"] is None for r in rows),
    }


def _fixed(spots: list[dict], approve) -> dict:
    """Score a reviewer that needs no model: approve(spot, hero_action) -> bool."""
    rows = []
    for s, a in cases(spots):
        ok = approve(s, a)
        other = ACTIONS[1 - ACTIONS.index(a)]
        rows.append(grade_review(s, a, {"grade": "good" if ok else "mistake",
                                        "better_line": "" if ok else f"{other} instead"}))
    return score(rows)


def baselines(spots: list[dict]) -> dict[str, dict]:
    def pot_odds(s: dict) -> str:
        return "call" if s["equity_vs_random"] >= s["need_equity"] else "fold"

    return {
        "oracle (exact range)": _fixed(spots, lambda s, a: a == s["best"]),
        "pot odds vs a random hand": _fixed(spots, lambda s, a: a == pot_odds(s)),
        "approve everything": _fixed(spots, lambda s, a: True),
        "flag everything": _fixed(spots, lambda s, a: False),
    }


_SPOT_ACT = re.compile(r"^(hero|villain) (checks|calls|bets|raises to)(?: ([\d.]+)bb)?$")
_BOARD_AT = {"flop": 3, "turn": 4, "river": 5}


def spot_history(spot: dict, hero_action: str) -> str:
    """The spot as a PokerStars hand history (blinds 0.5/1, so chips are big blinds) ending with
    hero's river `hero_action`: the input the LangGraph pipeline reviews in production.

    Spot actions are converted to PokerStars amounts (a call is the increment, a raise is written
    "raises <increment> to <total>"), and the result is checked to add up: parsed back, the pot
    before hero's decision and the price to call must equal the spot's `pot_bb` and `to_call_bb`.
    """
    if hero_action not in ACTIONS:
        raise ValueError(f"hero_action must be call or fold, not {hero_action!r}")
    name = {"hero": "Hero", "villain": "Villain"}
    hero_sb = spot["hero_position"].startswith("button")  # heads-up, the button posts the small blind
    sb, bb = ("Hero", "Villain") if hero_sb else ("Villain", "Hero")
    stack = spot["stacks_bb"]
    lines = [f"PokerStars Hand #{re.sub(r'[^0-9A-Za-z_]', '_', spot['id'])}: Hold'em No Limit (0.5/1)",
             f"Seat 1: Hero ({stack:g} in chips)", f"Seat 2: Villain ({stack:g} in chips)",
             f"{sb}: posts small blind 0.5", f"{bb}: posts big blind 1", "*** HOLE CARDS ***",
             f"Dealt to Hero [{' '.join(spot['hero'])}]"]
    board = spot["board"]
    for street in STREETS:
        acts = spot["streets"].get(street, [])
        if street != "preflop":
            n = _BOARD_AT[street]
            shown = f"[{' '.join(board[:3])}]" if n == 3 else f"[{' '.join(board[:n - 1])}] [{board[n - 1]}]"
            lines.append(f"*** {street.upper()} *** {shown}")
        put = {"Hero": 0.0, "Villain": 0.0}
        if street == "preflop":
            put[sb], put[bb] = 0.5, 1.0
        for act in acts:
            m = _SPOT_ACT.match(act)
            if not m:
                raise ValueError(f"spot {spot['id']}: can't render action {act!r}")
            who, verb, amt = name[m[1]], m[2], float(m[3] or 0)
            if verb == "checks":
                lines.append(f"{who}: checks")
            elif verb == "calls":
                lines.append(f"{who}: calls {amt:g}")
                put[who] += amt
            elif verb == "bets":
                lines.append(f"{who}: bets {amt:g}")
                put[who] += amt
            else:
                lines.append(f"{who}: raises {round(amt - max(put.values()), 2):g} to {amt:g}")
                put[who] = amt
    lines.append(f"Hero: calls {spot['to_call_bb']:g}" if hero_action == "call" else "Hero: folds")
    text = "\n".join(lines) + "\n"
    pot, to_call = _pot_before_last(parse_hand(text))
    if abs(pot - spot["pot_bb"]) > 0.051 or abs(to_call - spot["to_call_bb"]) > 0.051:
        raise ValueError(f"spot {spot['id']}: history adds up to pot {pot:g}bb, {to_call:g}bb to call, "
                         f"not {spot['pot_bb']:g}bb and {spot['to_call_bb']:g}bb")
    return text


def _pot_before_last(hand) -> tuple[float, float]:
    """(pot, hero's price to call) just before the hand's last action, from parsed actions."""
    pot, last = 0.0, {}
    for street in STREETS:
        street_put: dict[str, float] = {}
        acts = hand.actions[street]
        if street == "river":
            acts = acts[:-1]
        for a in acts:
            if a.verb in ("posts", "calls", "bets"):
                street_put[a.player] = street_put.get(a.player, 0.0) + a.amount
            elif a.verb == "raises":
                street_put[a.player] = a.amount
        pot += sum(street_put.values())
        last = street_put
    return pot, max(last.values(), default=0.0) - last.get(hand.hero, 0.0)


def pipeline_review(llm: LLM, spot: dict, hero_action: str, timeout_s: float = 90.0
                    ) -> tuple[dict | None, str, int]:
    """Run the full LangGraph pipeline (plan, parallel street reviews, judge with retries) on the
    spot's hand history and return (its river review or None, detail, judge rounds).

    No river review means the planner skipped the river or every attempt failed; it is graded as
    no verdict, like an unparseable single-call review.
    """
    report = review_hand(parse_hand(spot_history(spot, hero_action)), llm, timeout_s=timeout_s)
    river = next((r for r in report["reviews"] if r.get("street") == "river"), None)
    detail = "; ".join(report["errors"])[:200]
    if river is None:
        detail = detail or "pipeline produced no river review"
    elif "river" in report["unresolved"] or verdict(river) is None:
        detail, river = detail or f"judge left the river unresolved (grade {river.get('grade')!r})", None
    return river, detail, report["rounds"]


def run_model(spec: str, llm: LLM, spots: list[dict], condition: str = "facts",
              out_dir: Path = RESULTS, log=print, pipeline: bool = False) -> dict:
    """Review every case, append each graded row to a .jsonl as it lands (so a rerun resumes),
    then write the score next to it.

    `pipeline=True` reviews each case through the full LangGraph pipeline on the spot's hand
    history instead of one review call on the benchmark's description (`condition` is then
    "pipeline": the pipeline sees what it sees in production, the history and its own equity).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if pipeline:
        condition = "pipeline"
    slug = "".join(c if c.isalnum() else "-" for c in f"{spec}-{condition}").strip("-")
    log_path = out_dir / f"{slug}.jsonl"
    done = {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            row = json.loads(line)
            done[(row["spot"], row["hero_action"])] = row
    with log_path.open("a") as f:
        for i, (spot, action) in enumerate(cases(spots)):
            if (spot["id"], action) in done:
                continue
            extra = {}
            if pipeline:
                review, detail, extra["rounds"] = pipeline_review(llm, spot, action)
            else:
                review, detail = review_case(llm, spot, action, condition)
            if review is None and bench.refused(detail):
                raise RuntimeError(f"{spec}: the provider refused the request, nothing was scored ({detail})")
            row = {**grade_review(spot, action, review), "detail": detail,
                   "grade": review and review.get("grade"), "better_line": review and review.get("better_line"),
                   **extra}
            done[(spot["id"], action)] = row
            f.write(json.dumps(row) + "\n")
            f.flush()
            if (i + 1) % 50 == 0:
                log(f"{spec} [{condition}] {i + 1}/{2 * len(spots)}")
    rows = [done[(s["id"], a)] for s, a in cases(spots)]
    result = {"model": spec, "condition": condition, **score(rows)}
    (out_dir / f"{slug}.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def main(argv: list[str] | None = None) -> None:
    from . import models

    p = argparse.ArgumentParser(prog="handreview-verdicts", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("baselines", help="score the no-model reviewers as JSON")
    r = sub.add_parser("run", help="have models review every case and grade the verdicts")
    r.add_argument("--models", nargs="+", required=True)
    r.add_argument("--condition", default="facts", choices=bench.CONDITIONS)
    r.add_argument("--pipeline", action="store_true",
                   help="review through the full LangGraph pipeline on each spot's hand history")
    args = p.parse_args(argv)
    spots = bench.load_spots()
    if args.cmd == "baselines":
        print(json.dumps(baselines(spots), indent=1))
        return
    for spec in args.models:
        try:
            res = run_model(spec, models.resolve(spec), spots, args.condition, pipeline=args.pipeline)
        except Exception as e:  # noqa: BLE001 - one bad model must not sink the others
            print(f"{spec}: {e}", file=sys.stderr)
            continue
        print(f"{spec} [{res['condition']}] verdicts right {res['accuracy']:.1%}, "
              f"false alarms {res['false_alarm_rate']:.1%}, misses {res['miss_rate']:.1%}")


if __name__ == "__main__":
    main()
