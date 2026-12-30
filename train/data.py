"""Training spots: load the generator's .jsonl shards and keep them apart from the test set."""
from __future__ import annotations

import json
from pathlib import Path


def signature(spot: dict) -> tuple:
    """Two spots with the same cards, opponent and action are the same decision."""
    return (spot["villain"], tuple(spot["hero"]), tuple(spot["board"]),
            tuple(tuple(v) for v in spot["streets"].values()))


def load(paths: list[Path], test_spots: list[dict]) -> tuple[list[dict], dict]:
    """Every training spot that is not also a test spot, de-duplicated. Returns (spots, counts)."""
    held_out = {signature(s) for s in test_spots}
    seen, spots, dropped_test, dropped_dup = set(), [], 0, 0
    for path in sorted(paths):
        for line in Path(path).read_text().splitlines():
            spot = json.loads(line)
            sig = signature(spot)
            if sig in held_out:
                dropped_test += 1
            elif sig in seen:
                dropped_dup += 1
            else:
                seen.add(sig)
                spots.append(spot)
    return spots, {"kept": len(spots), "also_in_test": dropped_test, "duplicates": dropped_dup}
