"""Plain facts about a river spot that a person could read off the table.

Everything here comes from what the player can see: the cards, the action and the opponent type.
Nothing uses the answer key (equity against the opponent's real range, or the EV of calling).
The heuristics library is written against these facts.
"""
from __future__ import annotations

RANKS = "23456789TJQKA"
STRONG = ("two pair", "trips", "straight", "flush", "full house", "quads", "straight flush")


def _rank(card: str) -> int:
    return RANKS.index(card[0])


def _acts(lines: list[str], who: str) -> list[str]:
    return [line.split()[1] for line in lines if line.startswith(who)]


def facts(spot: dict) -> dict:
    hero, board = spot["hero"], spot["board"]
    streets = spot["streets"]
    river = streets["river"]
    hr, br = sorted((_rank(c) for c in hero), reverse=True), [_rank(c) for c in board]
    suits = [c[1] for c in board]
    top_suit = max(set(suits), key=suits.count)
    flush_cards = suits.count(top_suit)
    uniq = sorted(set(br))
    four_straight = any(sum(1 for r in uniq if lo <= r <= lo + 4) >= 4 for lo in range(-1, 10)) or (
        sum(1 for r in uniq if r <= 3) + (12 in uniq) >= 4)
    board_pairs = len(br) - len(set(br))
    hero_pairs_board = sorted({r for r in hr if r in br}, reverse=True)
    pocket = hr[0] == hr[1]
    board_sorted = sorted(set(br), reverse=True)

    made = spot["made_hand"]
    # "two pair" on a paired board, where only one of hero's cards plays, is really one pair
    counterfeit_two_pair = made == "two pair" and board_pairs >= 1 and len(hero_pairs_board) <= 1 and not pocket
    if made == "pair" or counterfeit_two_pair:
        if pocket and hr[0] > board_sorted[0]:
            pair_kind = "overpair"
        elif hero_pairs_board and hero_pairs_board[0] == board_sorted[0]:
            pair_kind = "top pair"
        elif hero_pairs_board or pocket:
            pair_kind = "weaker pair"
        else:
            pair_kind = "board pair only"
    else:
        pair_kind = ""

    before = spot["pot_bb"] - spot["to_call_bb"]          # the pot before this bet or raise went in
    v_flop, v_turn = _acts(streets["flop"], "villain"), _acts(streets["turn"], "villain")
    aggressive = ("bets", "raises")
    has_flush_suit = [c for c in hero if c[1] == top_suit]
    return {
        "villain": spot["villain"],
        "made_hand": made,
        "pair_kind": pair_kind,
        "counterfeit_two_pair": counterfeit_two_pair,
        "strong_hand": made in STRONG and not counterfeit_two_pair,
        "bluff_catcher": made in ("high card", "pair") or counterfeit_two_pair,
        "weak_bluff_catcher": made == "high card" or pair_kind in ("weaker pair", "board pair only"),
        # the bet as a share of the pot before it; for a raise this is only the extra to call, so check river_raise
        "bet_share": round(spot["to_call_bb"] / max(before, 0.01), 3),
        "need_equity": spot["need_equity"],
        "equity_vs_random": spot["equity_vs_random"],
        "river_raise": bool(river) and river[-1].startswith("villain raises"),
        "villain_bet_flop": any(a in aggressive for a in v_flop),
        "villain_bet_turn": any(a in aggressive for a in v_turn),
        "villain_checked_turn": "checks" in v_turn and not any(a in aggressive for a in v_turn),
        "villain_3bet_preflop": "raises" in _acts(streets["preflop"], "villain"),
        "triple_barrel": any(a in aggressive for a in v_flop) and any(a in aggressive for a in v_turn),
        "board_paired": board_pairs >= 1,
        "three_flush": flush_cards >= 3,
        "four_flush": flush_cards >= 4,
        "four_straight": four_straight,
        "hero_has_flush": made in ("flush", "straight flush"),
        "nut_flush_blocker": flush_cards >= 3 and any(c[0] == "A" for c in has_flush_suit) and made not in ("flush", "straight flush"),
        "in_position": spot["hero_position"].startswith("button"),
        "pot_bb": spot["pot_bb"],
    }


def describe(spot: dict) -> str:
    """One paragraph in words, used as the text query when searching the heuristics library."""
    f = facts(spot)
    size = ("a raise" if f["river_raise"] else "a small bet" if f["bet_share"] <= 0.4 else "a medium bet" if f["bet_share"] < 0.9
            else "a pot-sized bet" if f["bet_share"] <= 1.1 else "an overbet")
    line = ("raised after hero bet" if f["river_raise"] else "bets flop, turn and river" if f["triple_barrel"]
            else "checks the turn then bets the river" if f["villain_checked_turn"] else "bets the river")
    hand = f["pair_kind"] or f["made_hand"]
    board = ", ".join(x for x, on in (("paired board", f["board_paired"]), ("four to a flush", f["four_flush"]),
                                      ("three to a flush", f["three_flush"] and not f["four_flush"]),
                                      ("four to a straight", f["four_straight"])) if on) or "dry unpaired board"
    return (f"River decision facing {size}. The opponent ({spot['villain_style']}) {line}. "
            f"Hero holds {hand}{' as a bluff-catcher' if f['bluff_catcher'] else ''} on a {board}. "
            f"Needs {f['need_equity']:.0%} equity to call.")
