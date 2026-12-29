"""Parse PokerStars-style NLHE hand histories into a structured Hand."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

STREETS = ("preflop", "flop", "turn", "river")

# PokerStars writes thousands with commas ("1,000/2,000", "(45,210 in chips)", "raises 2,000 to
# 4,000"). The lookbehind stops a match from starting mid-number ("000/2,000" out of
# "1,000/2,000"); commas are stripped by `_num`.
_NUM = r"(?<![\d,.])\d[\d,]*(?:\.\d+)?"
_HEADER = re.compile(rf"Hand #(?P<id>\w+).*?\$?(?P<sb>{_NUM})/\$?(?P<bb>{_NUM})")
_SEAT = re.compile(rf"Seat (?P<seat>\d+): (?P<name>.+?) \(\$?(?P<stack>{_NUM})")
_DEALT = re.compile(r"Dealt to (?P<name>.+?) \[(?P<cards>[^\]]+)\]")
_BOARD = re.compile(r"\*\*\* (?P<street>FLOP|TURN|RIVER) \*\*\*(?P<cards>.*)")
_ANTE = re.compile(rf"(?P<name>[^:]+): posts the ante \$?(?P<a>{_NUM})")
_ACTION = re.compile(
    r"(?P<name>[^:]+): (?P<verb>posts|folds|checks|calls|bets|raises)"
    rf"(?: (?:small|big) blind)?(?: \$?(?P<a>{_NUM}))?(?: to \$?(?P<to>{_NUM}))?"
)


def _num(text: str) -> float:
    return float(text.replace(",", ""))


@dataclass
class Action:
    player: str
    verb: str  # posts, folds, checks, calls, bets, raises, or antes (dead money, not a street bet)
    amount: float = 0.0  # chips put in by this action ("raises 4 to 6" -> 6)


@dataclass
class Hand:
    id: str
    small_blind: float
    big_blind: float
    stacks: dict[str, float] = field(default_factory=dict)
    hero: str | None = None
    hero_cards: list[str] = field(default_factory=list)
    board: list[str] = field(default_factory=list)
    actions: dict[str, list[Action]] = field(default_factory=lambda: {s: [] for s in STREETS})

    def streets_played(self) -> list[str]:
        return [s for s in STREETS if self.actions[s]]

    def board_on(self, street: str) -> list[str]:
        return self.board[: {"preflop": 0, "flop": 3, "turn": 4, "river": 5}[street]]

    def street_summary(self, street: str) -> str:
        acts = ", ".join(
            f"{a.player} {a.verb}{f' {a.amount:g}' if a.amount else ''}" for a in self.actions[street]
        )
        board = " ".join(self.board_on(street)) or "-"
        return f"{street} | board: {board} | {acts}"


class ParseError(ValueError):
    pass


def parse_hand(text: str) -> Hand:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines or not (m := _HEADER.search(lines[0])):
        raise ParseError("missing 'Hand #<id> ... <sb>/<bb>' header")
    hand = Hand(id=m["id"], small_blind=_num(m["sb"]), big_blind=_num(m["bb"]))

    street = "preflop"
    for line in lines[1:]:
        if m := _SEAT.match(line):
            hand.stacks[m["name"]] = _num(m["stack"])
        elif m := _DEALT.match(line):
            hand.hero, hand.hero_cards = m["name"], m["cards"].split()
        elif m := _BOARD.match(line):
            street = m["street"].lower()
            cards = re.findall(r"\[([^\]]+)\]", m["cards"])
            hand.board = " ".join(cards).split()
        elif line.startswith("***"):
            continue
        elif (m := _ANTE.match(line)) or (m := _ACTION.match(line)):
            if m["name"] not in hand.stacks:
                raise ParseError(f"action by unseated player: {m['name']!r}")
            g = m.groupdict()
            raw = g.get("to") or g.get("a")
            hand.actions[street].append(
                Action(m["name"], g.get("verb", "antes"), _num(raw) if raw else 0.0))

    if hand.hero is None:
        raise ParseError("no 'Dealt to' line, can't tell who hero is")
    return hand
