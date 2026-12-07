import json

from handreview import bench, heuristics
from handreview.spotfacts import describe, facts

CARDS = heuristics.load_library()
MEASURED = heuristics.load_measured()
SPOTS = bench.load_spots()


def test_every_card_has_text_sources_and_a_test():
    assert len({c["id"] for c in CARDS}) == len(CARDS) >= 30
    assert {c["id"] for c in CARDS} == set(heuristics.APPLIES)
    for c in CARDS:
        assert c["rule"] and c["why"] and c["sources"], c["id"]
        assert c["advice"] in (None, "call", "fold")
        assert all(s["title"] and (s["url"].startswith("https://") or s["title"].startswith("Book:")) for s in c["sources"])


def test_facts_never_use_the_answer_key():
    spot = dict(SPOTS[0])
    base = facts(spot)
    spot |= {"equity_vs_range": 0.123, "ev_call_bb": -99.0, "best": "nope"}
    assert facts(spot) == base and describe(spot)


def test_counterfeit_two_pair_and_raises_are_read_correctly():
    spot = dict(SPOTS[0], hero=["Kd", "7c"], board=["Ks", "9h", "9d", "4c", "2s"], made_hand="two pair",
                streets={"preflop": [], "flop": [], "turn": ["villain checks", "hero checks"],
                         "river": ["hero bets 5bb", "villain raises to 20bb"]}, pot_bb=35, to_call_bb=15)
    f = facts(spot)
    assert f["counterfeit_two_pair"] and f["pair_kind"] == "top pair" and f["bluff_catcher"] and not f["strong_hand"]
    assert f["river_raise"] and f["villain_checked_turn"] and not f["triple_barrel"]
    assert not heuristics.APPLIES["small-bet-defend-wide"](f)      # size rules are about bets, not raises


def test_measure_scores_an_instruction_against_the_exact_answer():
    card = next(c for c in CARDS if c["id"] == "nit-bets-river")
    hit = [s for s in SPOTS if heuristics.APPLIES[card["id"]](facts(s))]
    got = heuristics.measure(SPOTS, [card])[card["id"]]
    assert got["applies"] == len(hit) > 0
    assert abs(got["right"] - sum(s["best"] == "fold" for s in hit) / len(hit)) < 1e-3
    assert got["bb_lost_per_use"] >= 0 and set(got["by_villain"]) == {"nit"}


def test_the_saved_record_came_from_practice_spots_not_the_test_set():
    saved = json.loads(heuristics.MEASURED.read_text())
    assert saved["practice_spots"] >= 5000
    assert 0.9 < saved["cards"]["nit-bets-river"]["right"] <= 1


def test_retrieval_puts_proven_instructions_first_and_drops_unproven_ones():
    nit = next(s for s in SPOTS if heuristics.APPLIES["nit-bets-river"](facts(s)))
    got = heuristics.retrieve(nit, CARDS, MEASURED, k=3)
    assert got[0]["id"] == "nit-bets-river" and len(got) == 3 and len({c["id"] for c in got}) == 3
    # the small-bet rule is right about 13% of the time against a calling station, so it must not be shown as advice
    station = [s for s in SPOTS if s["villain"] == "station" and heuristics.APPLIES["small-bet-defend-wide"](facts(s))]
    assert station
    for s in station:
        assert "small-bet-defend-wide" not in {c["id"] for c in heuristics.retrieve(s, CARDS, MEASURED, k=5)}


def test_rules_player_and_coach_prompt():
    picks = [heuristics.rules_player(s, CARDS, MEASURED) for s in SPOTS]
    acc = sum(a == s["best"] for (a, _), s in zip(picks, SPOTS, strict=True)) / len(SPOTS)
    assert acc > 0.7 and {a for a, _ in picks} == {"call", "fold"}
    text = bench.prompt(SPOTS[0], "coach")
    assert "Coaching notes" in text and text.count("\n- ") >= 1 and bench.prompt(SPOTS[0], "read") in text.replace(
        text[text.index("Coaching notes"):text.index("Answer with JSON")], "")
    assert "coach" not in bench.CONDITIONS and "coach" in bench.ALL_CONDITIONS
