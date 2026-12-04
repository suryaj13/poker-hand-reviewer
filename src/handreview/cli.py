"""`handreview path/to/hand.txt` prints a JSON review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .graph import review_hand
from .llm import AnthropicLLM
from .parser import parse_hand


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="handreview")
    p.add_argument("hand_file")
    p.add_argument("--model", default="claude-sonnet-5-5")
    p.add_argument("--max-rounds", type=int, default=2)
    args = p.parse_args(argv)

    hand = parse_hand(Path(args.hand_file).read_text())
    report = review_hand(hand, AnthropicLLM(args.model), max_rounds=args.max_rounds)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
