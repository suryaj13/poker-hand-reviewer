"""The review pipeline as a LangGraph graph.

    plan ──Send per street──> review_street (parallel) ──> judge ──┬─> finalize
                                     ^                              │
                                     └──── retry rejected streets ──┘  (up to max_rounds)
"""

from __future__ import annotations

import functools
import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .equity import describe, equity
from .llm import LLM, LLMError, call_json
from .parser import Hand
from .ranges import equity_vs_range, infer_range

REVIEW_KEYS = {"street", "hero_action", "grade", "reason", "better_line"}
GRADES = {"good", "ok", "mistake", "blunder"}


def _merge(a: dict, b: dict) -> dict:
    return {**a, **b}


class State(TypedDict, total=False):
    hand: Hand
    focus: list[str]
    reviews: Annotated[dict, _merge]  # street -> latest review
    feedback: dict  # street -> why the judge rejected it
    rejected: list[str]
    round: int
    errors: Annotated[list, operator.add]
    report: dict


def _label(hand: Hand) -> str:
    """Game name for prompts. Hold'em stays "NLHE", the text the web app's prompts share."""
    return "NLHE" if hand.game == "holdem" else hand.game_name


def equity_line(hand: Hand, street: str) -> str:
    """Computed facts the reviewer should use instead of guessing (equity.py)."""
    board = hand.board_on(street)
    eq = _equity(tuple(hand.hero_cards), tuple(board), hand.game)
    rule = " (Omaha: exactly two hole cards play)" if hand.game == "omaha" else ""
    line = (f"Computed: hero has {describe(hand.hero_cards, board, hand.game)}{rule}; "
            f"equity vs a random hand {eq:.0%}")
    vr = infer_range(hand, street) if hand.game == "holdem" else None  # presets are hold'em ranges
    if vr is not None:
        req = equity_vs_range(hand.hero_cards, board, vr.combos)
        line += (f"; equity vs {vr.villain}'s likely range ({vr.label()}, "
                 f"{len(vr.combos)} combos) {req:.0%}")
    return line + ". Use these numbers, don't guess."


@functools.lru_cache(maxsize=256)
def _equity(hole: tuple[str, ...], board: tuple[str, ...], game: str) -> float:
    """Same numbers every time for the same spot (seeded), so a judge retry doesn't redo them."""
    return equity(list(hole), list(board), iters=3000 if game == "holdem" else 6000, game=game)


def build_graph(llm: LLM, max_rounds: int = 2, timeout_s: float = 30.0):
    def plan(state: State) -> dict:
        hand = state["hand"]
        played = hand.streets_played()
        prompt = (
            f"You are a poker coach. Given this {_label(hand)} hand, list which streets contain hero "
            "decisions worth reviewing.\n"
            f"Hero: {hand.hero} holding {' '.join(hand.hero_cards)}\n"
            + "\n".join(hand.street_summary(s) for s in played)
            + '\nReturn JSON: {"focus": ["preflop", ...]}'
        )
        try:
            focus = [s for s in call_json(llm, prompt, {"focus"}, timeout_s=timeout_s)["focus"]
                     if s in played]
        except LLMError as e:
            return {"focus": played, "round": 0, "errors": [f"plan: {e}"]}
        return {"focus": focus or played, "round": 0}

    def fan_out(state: State) -> list[Send]:
        targets = state.get("rejected") or state["focus"]
        return [
            Send("review_street", {"hand": state["hand"], "street": s,
                                   "feedback": state.get("feedback", {}).get(s)})
            for s in targets
        ]

    def review_street(payload: dict) -> dict:
        hand, street = payload["hand"], payload["street"]
        prompt = (
            f"Review hero's play on the {street} only.\n"
            f"Hero: {hand.hero} holding {' '.join(hand.hero_cards)}, blinds "
            f"{hand.small_blind:g}/{hand.big_blind:g}, stacks {hand.stacks}\n"
            f"{hand.street_summary(street)}\n"
            f"{equity_line(hand, street)}\n"
            + (f"A judge rejected your previous review: {payload['feedback']}\n"
               if payload.get("feedback") else "")
            + f"grade must be one of {sorted(GRADES)}.\n"
            'Return JSON: {"street", "hero_action", "grade", "reason", "better_line"}'
        )
        try:
            review = call_json(llm, prompt, REVIEW_KEYS, timeout_s=timeout_s)
        except LLMError as e:
            return {"errors": [f"review {street}: {e}"]}
        review["street"] = street
        return {"reviews": {street: review}}

    def judge(state: State) -> dict:
        feedback: dict[str, str] = {}
        for street in state["focus"]:
            review = state.get("reviews", {}).get(street)
            if review is None:
                feedback[street] = "no review produced"
            elif review["grade"] not in GRADES:
                feedback[street] = f"grade {review['grade']!r} not in {sorted(GRADES)}"
            elif review["grade"] in {"mistake", "blunder"} and not str(review["better_line"]).strip():
                feedback[street] = "graded a mistake but gave no better line"
            elif len(str(review["reason"]).split()) < 5:
                feedback[street] = "reason too short to be useful"
        return {"rejected": list(feedback), "feedback": feedback, "round": state["round"] + 1}

    def after_judge(state: State):
        if state["rejected"] and state["round"] < max_rounds:
            return fan_out(state)
        return "finalize"

    def finalize(state: State) -> dict:
        reviews = state.get("reviews", {})
        ordered = [reviews[s] for s in state["focus"] if s in reviews]
        return {"report": {
            "hand_id": state["hand"].id,
            "reviews": ordered,
            "unresolved": state.get("rejected", []),
            "rounds": state["round"],
            "errors": state.get("errors", []),
        }}

    g = StateGraph(State)
    g.add_node("plan", plan)
    g.add_node("review_street", review_street)
    g.add_node("judge", judge)
    g.add_node("finalize", finalize)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", fan_out, ["review_street"])
    g.add_edge("review_street", "judge")
    g.add_conditional_edges("judge", after_judge, ["review_street", "finalize"])
    g.add_edge("finalize", END)
    return g.compile()


def review_hand(hand: Hand, llm: LLM, **kw) -> dict:
    return build_graph(llm, **kw).invoke({"hand": hand})["report"]
