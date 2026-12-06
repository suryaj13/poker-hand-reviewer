"""`handreview path/to/hand.txt` prints a JSON review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .graph import review_hand
from .models import resolve
from .parser import parse_hand


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="handreview")
    p.add_argument("hand_file")
    p.add_argument("--model", default="anthropic:claude-sonnet-5-5",
                   help="provider:model, e.g. openrouter:meta-llama/llama-3.3-70b-instruct:free or llm7:<id> (see models.py)")
    p.add_argument("--max-rounds", type=int, default=2)
    args = p.parse_args(argv)

    hand = parse_hand(Path(args.hand_file).read_text())
    spec = args.model if ":" in args.model else f"anthropic:{args.model}"  # bare names keep working
    report = review_hand(hand, resolve(spec), max_rounds=args.max_rounds)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
