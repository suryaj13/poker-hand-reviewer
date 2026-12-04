"""Regenerate every figure in assets/ from real runs of the parser and the LangGraph pipeline.

The retry trace runs the compiled graph with the same ScriptedLLM the tests use (no API key
needed), so every node event drawn here is something the graph actually did.

    pip install -e ".[dev,viz]" && python scripts/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from test_graph import ScriptedLLM, good

from handreview.graph import build_graph
from handreview.parser import STREETS, Hand, parse_hand

ASSETS = ROOT / "assets"
SAMPLE = (ROOT / "data" / "hands" / "sample_1.txt").read_text()
BG, PANEL, GRID, FG, MUTED = "#0d1117", "#161b22", "#30363d", "#e6edf3", "#8b949e"
GREEN, RED, BLUE, PURPLE, YELLOW = "#3fb950", "#f85149", "#58a6ff", "#d2a8ff", "#d29922"
FELT = "#0f3d2e"
SUITS = {"h": ("♥", "#e5534b"), "d": ("♦", "#e5534b"), "s": ("♠", "#1f2328"), "c": ("♣", "#1f2328")}

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": FG,
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 12,
})


# -- real pipeline run --------------------------------------------------------------------
def scripted_run() -> list[tuple[str, dict]]:
    """flop passes, river is rejected then fixed on retry, turn stays broken -> unresolved."""
    lazy_river = json.dumps({"street": "river", "hero_action": "fold", "grade": "mistake",
                             "reason": "bad fold", "better_line": ""})
    fixed_river = good("river", "mistake").replace(
        '"better_line": ""', '"better_line": "call, villain bluffs missed draws here"')
    lazy_turn = json.dumps({"street": "turn", "hero_action": "check", "grade": "meh",
                            "reason": "?", "better_line": ""})
    llm = ScriptedLLM(["flop", "turn", "river"], {
        "flop": [good("flop")], "turn": [lazy_turn], "river": [lazy_river, fixed_river]})
    events = []
    graph = build_graph(llm, max_rounds=2)
    for ev in graph.stream({"hand": parse_hand(SAMPLE)}, stream_mode="updates"):
        for node, upd in ev.items():
            events.append((node, upd or {}))
    return events


def supersteps(events) -> list[list[tuple[str, str, str]]]:
    """Group node events into graph supersteps: [(lane, label, color), ...] per step."""
    steps, cur = [], []
    for node, upd in events:
        if node == "review_street":
            street = next(iter(upd["reviews"]))
            cur.append((street, f"review {street}", BLUE))
            continue
        if cur:
            steps.append(cur)
            cur = []
        if node == "plan":
            steps.append([("plan", "plan: " + ", ".join(upd["focus"]), PURPLE)])
        elif node == "judge":
            rej = upd["rejected"]
            label = f"judge round {upd['round']}: " + (f"reject {', '.join(rej)}" if rej else "ok")
            steps.append([("judge", label, RED if rej else GREEN)])
        elif node == "finalize":
            steps.append([("finalize", "finalize", GREEN)])
    return steps


# -- figures ------------------------------------------------------------------------------
LANES = ["plan", "flop", "turn", "river", "judge", "finalize"]


def fig_trace(events) -> None:
    steps = supersteps(events)
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    ax.set_facecolor(PANEL)
    for x, step in enumerate(steps):
        for lane, label, color in step:
            y = LANES.index(lane)
            ax.add_patch(FancyBboxPatch((x + 0.06, y - 0.32), 0.88, 0.64,
                                        boxstyle="round,pad=0.02,rounding_size=0.12",
                                        fc=color, ec="none", alpha=0.9))
            short = label if len(label) < 22 else label.split(":")[0]
            ax.text(x + 0.5, y, short, ha="center", va="center", fontsize=9.5, color=BG,
                    fontweight="bold")
    judge_steps = [(x, s[0][1]) for x, s in enumerate(steps) if s[0][0] == "judge"]
    for x, label in judge_steps:
        ax.text(x + 0.5, LANES.index("judge") + 0.55, label.split(": ", 1)[1], ha="center",
                fontsize=9, color=MUTED)
    ax.set_yticks(range(len(LANES)), ["plan", "review: flop", "review: turn", "review: river",
                                      "judge", "finalize"])
    ax.set_xticks([x + 0.5 for x in range(len(steps))], [f"step {x}" for x in range(len(steps))])
    ax.tick_params(colors=MUTED, length=0)
    ax.set_xlim(0, len(steps))
    ax.set_ylim(len(LANES) - 0.4, -0.6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("a real graph run: river gets fixed on retry, turn gets reported as unresolved",
                 loc="left", fontsize=15, fontweight="bold", pad=12)
    fig.text(0.01, 0.015, "scripted LLM from tests/test_graph.py · max_rounds=2 · streets in "
             "the same column run in parallel (LangGraph Send)", fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ASSETS / "retry_trace.png", dpi=160)
    plt.close(fig)


NODES = {"plan": (0.10, 0.55), "flop": (0.36, 0.80), "turn": (0.36, 0.55),
         "river": (0.36, 0.30), "judge": (0.62, 0.55), "finalize": (0.86, 0.55)}


def gif_pipeline(events) -> None:
    steps = supersteps(events)
    fig = plt.figure(figsize=(9, 4.4))
    ax = fig.add_axes([0, 0, 1, 0.86])
    ax.set_xlim(0, 1)
    ax.set_ylim(0.1, 1)
    ax.axis("off")
    fig.text(0.03, 0.92, "plan → parallel reviewers → judge → retry", fontsize=16,
             fontweight="bold")
    status = fig.text(0.03, 0.05, "", fontsize=11, color=MUTED, family="DejaVu Sans Mono")
    for s in ("flop", "turn", "river"):
        for a, b in (("plan", s), (s, "judge")):
            ax.add_patch(FancyArrowPatch(NODES[a], NODES[b], arrowstyle="-|>", color=GRID,
                                         mutation_scale=14, shrinkA=38, shrinkB=38, lw=1.4))
    ax.add_patch(FancyArrowPatch(NODES["judge"], NODES["finalize"], arrowstyle="-|>",
                                 color=GRID, mutation_scale=14, shrinkA=38, shrinkB=42, lw=1.4))
    ax.add_patch(FancyArrowPatch((0.62, 0.64), (0.44, 0.84), connectionstyle="arc3,rad=0.4",
                                 arrowstyle="-|>", color=RED, ls="--", lw=1.2, alpha=0.6,
                                 mutation_scale=12))
    ax.text(0.56, 0.86, "retry rejected streets", color=RED, fontsize=9, alpha=0.8)
    boxes = {}
    for name, (x, y) in NODES.items():
        label = f"review\n{name}" if name in ("flop", "turn", "river") else name
        box = FancyBboxPatch((x - 0.075, y - 0.075), 0.15, 0.15,
                             boxstyle="round,pad=0.01,rounding_size=0.02", fc=PANEL, ec=GRID,
                             lw=1.5)
        ax.add_patch(box)
        ax.text(x, y, label, ha="center", va="center", fontsize=11, fontweight="bold")
        boxes[name] = box
    frames = [i for i in range(len(steps)) for _ in range(6)] + [len(steps) - 1] * 12
    log: list[str] = []

    def update(f):
        i = frames[f]
        for box in boxes.values():
            box.set_facecolor(PANEL)
            box.set_edgecolor(GRID)
        for lane, label, color in steps[i]:
            boxes[lane].set_facecolor(color + "55")
            boxes[lane].set_edgecolor(color)
            if f == 0 or frames[f - 1] != i:
                log.append(label)
        status.set_text("> " + log[-1] if log else "")
        return list(boxes.values()) + [status]

    anim = animation.FuncAnimation(fig, update, frames=len(frames))
    anim.save(ASSETS / "pipeline.gif", writer=animation.PillowWriter(fps=6), dpi=100)
    plt.close(fig)


def draw_card(ax, x, y, card, w=0.055, h=0.17):
    rank, suit = card[:-1], card[-1]
    sym, color = SUITS[suit]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.008",
                                fc="#f6f8fa", ec="#d0d7de", lw=1))
    ax.text(x + w / 2, y + h * 0.62, rank.replace("T", "10"), ha="center", va="center",
            fontsize=17, fontweight="bold", color=color)
    ax.text(x + w / 2, y + h * 0.27, sym, ha="center", va="center", fontsize=17, color=color,
            family="DejaVu Sans")


def pot_by_street(hand: Hand) -> dict[str, float]:
    """Chips in the middle at the end of each street, replaying amounts from the parser."""
    pot, out = 0.0, {}
    for street in STREETS:
        committed: dict[str, float] = {}
        for a in hand.actions[street]:
            if a.verb == "raises":
                committed[a.player] = a.amount
            elif a.verb in ("posts", "calls", "bets"):
                committed[a.player] = committed.get(a.player, 0.0) + a.amount
        live = sorted(committed.values(), reverse=True) + [0.0]
        if hand.actions[street] and hand.actions[street][-1].verb == "folds":
            live[0] = live[1]  # the uncalled part of the last bet goes back to the bettor
        pot += sum(live)
        if hand.actions[street]:
            out[street] = pot
    return out


def fig_hand(hand: Hand) -> None:
    fig = plt.figure(figsize=(12, 5.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.02, 0.05), 0.96, 0.78, boxstyle="round,rounding_size=0.06",
                                fc=FELT, ec="#1a6b4f", lw=3))
    fig.text(0.03, 0.91, f"hand #{hand.id} · \\${hand.small_blind:g}/\\${hand.big_blind:g} NLHE · "
             "parsed from a raw PokerStars history", fontsize=15, fontweight="bold")
    ax.text(0.06, 0.73, f"{hand.hero} (hero)", fontsize=12, color="#c9d1d9")
    for i, c in enumerate(hand.hero_cards):
        draw_card(ax, 0.06 + i * 0.065, 0.50, c)
    pots = pot_by_street(hand)
    for col, street in enumerate(hand.streets_played()):
        x0 = 0.24 + col * 0.185
        ax.text(x0, 0.73, f"{street}  ·  pot ${pots[street]:g}", fontsize=12, fontweight="bold",
                color="#7ee2b8")
        board = hand.board_on(street)
        new = board[-1:] if street in ("turn", "river") else board
        for i, c in enumerate(new):
            draw_card(ax, x0 + i * 0.053, 0.50, c, w=0.045, h=0.15)
        for j, a in enumerate(hand.actions[street][:5]):
            amt = f"{' to' if a.verb == 'raises' else ''} ${a.amount:g}" if a.amount else ""
            color = YELLOW if a.player == hand.hero else "#c9d1d9"
            ax.text(x0, 0.40 - j * 0.06, f"{a.player} {a.verb}{amt}", fontsize=11, color=color,
                    family="DejaVu Sans Mono")
    fig.savefig(ASSETS / "hand_replay.png", dpi=150)
    plt.close(fig)


def banner(out: str, size: tuple[float, float]) -> None:
    fig = plt.figure(figsize=size)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.text(0.05, 0.70, "poker-hand-reviewer", fontsize=46, fontweight="bold")
    fig.text(0.05, 0.55, "a multi-agent poker coach that doesn't trust itself", fontsize=19,
             color=MUTED)
    fig.text(0.05, 0.40, "LangGraph · parallel reviewers · LLM judge · bounded retries",
             fontsize=13.5, color=BLUE, family="DejaVu Sans Mono")
    fig.text(0.05, 0.15, "every failure path is tested, without an API key", fontsize=15)
    fig.text(0.05, 0.04, "github.com/suryaj13/poker-hand-reviewer", fontsize=11, color=MUTED,
             family="DejaVu Sans Mono")
    aspect = size[0] / size[1]
    for i, c in enumerate(["Ah", "Kd", "Ks", "7d", "2c"]):
        draw_card(ax, 0.66 + i * 0.062, 0.42, c, w=0.055, h=0.055 * aspect * 1.4)
    fig.savefig(ASSETS / out, dpi=100)
    plt.close(fig)


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    events = scripted_run()
    for node, upd in events:
        print(node, {k: v for k, v in upd.items() if k in ("focus", "rejected", "round")})
    fig_trace(events)
    gif_pipeline(events)
    fig_hand(parse_hand(SAMPLE))
    banner("banner.png", (12.8, 4.0))
    banner("social_preview.png", (12.8, 6.4))


if __name__ == "__main__":
    main()
