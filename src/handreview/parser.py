"""Parse PokerStars-style hold'em and Omaha (4-card) hand histories into a structured Hand.

The game is read from the header ("Hold'em No Limit", "Omaha Pot Limit", ...). It matters
beyond the prompt text: Omaha plays exactly two hole cards with three from the board, so
equity and made-hand descriptions are computed differently (equity.py). Games whose numbers
this code would get wrong (Hi/Lo splits, 5- and 6-card Omaha, stud, draw) are refused with a
ParseError instead of being reviewed with hold'em math.
"""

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


# Header text -> (game, hole cards). Checked in order: "5 Card Omaha" must not match "Omaha".
_UNSUPPORTED = ("Hi/Lo", "5 Card", "6 Card", "Courchevel", "Stud", "Razz", "Draw", "Badugi",
                "HORSE", "8-Game", "Mixed")
_GAMES = (("Omaha", "omaha", 4), ("Hold'em", "holdem", 2), ("Holdem", "holdem", 2))
_GAME_NAME = re.compile(r"(Hold'?em|Omaha)\s+(No Limit|Pot Limit|Limit)", re.IGNORECASE)


def _game(header: str) -> tuple[str, str]:
    """(game, name for prompts) from a header line; hold'em when it names no game."""
    for word in _UNSUPPORTED:
        if word.lower() in header.lower():
            raise ParseError(f"unsupported game ({word!r} in the header): only hold'em and "
                             "4-card Omaha hands can be reviewed")
    named = _GAME_NAME.search(header)
    for word, game, _ in _GAMES:
        if word.lower() in header.lower():
            return game, named[0] if named else word
    return "holdem", "Hold'em No Limit"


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
    game: str = "holdem"  # "holdem" or "omaha": which hole-card rule equity.py uses
    game_name: str = "Hold'em No Limit"  # as the header says it, for prompts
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
    game, game_name = _game(lines[0])
    hand = Hand(id=m["id"], small_blind=_num(m["sb"]), big_blind=_num(m["bb"]), game=game,
                game_name=game_name)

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
    want = {g: n for _, g, n in _GAMES}[hand.game]
    if len(hand.hero_cards) != want:
        raise ParseError(f"{hand.game_name} deals {want} hole cards, but hero was dealt "
                         f"{len(hand.hero_cards)}: {' '.join(hand.hero_cards)}")
    return hand
