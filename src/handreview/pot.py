"""Pot math at each of hero's decisions, computed from the hand history so the reviewer
doesn't have to add up chips itself (models get this wrong often enough to matter).

For every action hero takes (not blinds or antes) this replays the chips to that moment:

- pot: everything in the middle before hero acts, antes and blinds included
- to_call: the price to continue, capped at hero's stack (an all-in call for less)
- required equity: to_call / (pot hero can win after calling). Chips another player put in
  beyond what hero's whole stack can match are a side pot hero can't win, so each player's
  contribution counts only up to hero's stack.
- effective stack: hero's chips behind vs the deepest opponent still in the hand
- SPR: effective stack / pot

Amounts follow the parser: "raises X to Y" is Y for the street, "calls X" and "bets X" add X,
blinds and antes are posted amounts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .parser import STREETS, Action, Hand


@dataclass(frozen=True)
class Decision:
    street: str
    action: Action  # what hero did
    pot: float  # in the middle before hero acted
    to_call: float  # 0 = hero could check
    winnable: float  # pot hero plays for if it calls (equals pot when to_call is 0)
    behind: float  # hero's chips before acting
    effective: float  # min(behind, deepest live opponent's chips behind)

    @property
    def required_equity(self) -> float:
        """Share of the pot hero must win for a call to break even (0 when nothing to call)."""
        return self.to_call / self.winnable if self.to_call else 0.0

    @property
    def spr(self) -> float:
        return self.effective / self.pot if self.pot else float("inf")


def decisions(hand: Hand) -> list[Decision]:
    """Hero's decisions in hand order, with the pot math at each one."""
    total = dict.fromkeys(hand.stacks, 0.0)  # chips each player has put in, all streets
    folded: set[str] = set()
    out = []
    for street in STREETS:
        street_in = dict.fromkeys(hand.stacks, 0.0)
        for a in hand.actions[street]:
            if a.player == hand.hero and a.verb not in ("posts", "antes"):
                out.append(_decision(hand, street, a, total, street_in, folded))
            if a.verb == "folds":
                folded.add(a.player)
            elif a.verb == "antes":  # dead money, not part of the street's bet
                total[a.player] += a.amount
            elif a.verb == "raises":
                total[a.player] += a.amount - street_in[a.player]
                street_in[a.player] = a.amount
            elif a.verb in ("posts", "calls", "bets"):
                total[a.player] += a.amount
                street_in[a.player] += a.amount
    return out


def _decision(hand: Hand, street: str, a: Action, total: dict, street_in: dict,
              folded: set) -> Decision:
    hero = hand.hero
    behind = hand.stacks[hero] - total[hero]
    call = min(max(street_in.values()) - street_in[hero], behind)
    cap = hand.stacks[hero]  # the most hero can ever put in, so the most it can win from anyone
    winnable = sum(min(v, cap) for p, v in total.items() if p != hero) + total[hero] + call
    live = [hand.stacks[p] - total[p] for p in hand.stacks if p != hero and p not in folded]
    return Decision(street, a, pot=sum(total.values()), to_call=call,
                    winnable=winnable if call else sum(total.values()), behind=behind,
                    effective=min(behind, max(live, default=0.0)))


def _pct(x: float) -> str:
    """Whole percent, halves rounded up: the same digits docs/engine.js prints."""
    return f"{math.floor(x * 100 + 0.5)}%"


def _one_dp(x: float) -> str:
    return f"{math.floor(x * 10 + 0.5) / 10:.1f}" if math.isfinite(x) else "-"


def pot_line(hand: Hand, street: str) -> str:
    """One prompt line per street: the pot math at each of hero's decisions there."""
    parts = []
    for d in decisions(hand):
        if d.street != street:
            continue
        if d.to_call:
            facing = (f"facing {d.to_call:g} to call into {d.pot:g} (pot {d.winnable:g} after the "
                      f"call), a call needs {_pct(d.required_equity)} equity")
        else:
            facing = f"pot {d.pot:g}, nothing to call"
        parts.append(f"before hero {d.action.verb}: {facing}; effective stack {d.effective:g} "
                     f"(SPR {_one_dp(d.spr)})")
    if not parts:
        return ""
    return "Pot math: " + "; ".join(parts) + "."


__all__ = ["Decision", "decisions", "pot_line"]
