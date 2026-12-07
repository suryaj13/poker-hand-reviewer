import json
import subprocess
import sys
from pathlib import Path

from handreview import bench

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
import baseline

import data


def test_training_data_never_contains_a_test_spot(tmp_path):
    test = bench.load_spots()
    fresh = dict(test[0], id="x", hero=["2c", "2d"])
    shard = tmp_path / "train-0.jsonl"
    shard.write_text("\n".join(json.dumps(s) for s in (test[0], test[1], fresh, fresh)) + "\n")
    spots, counts = data.load([shard], test)
    assert counts == {"kept": 1, "also_in_test": 2, "duplicates": 1} and spots[0]["id"] == "x"


def test_reference_model_runs_and_writes_a_leaderboard_row(tmp_path):
    # trained on the test spots themselves just to exercise the code path; the real run uses fresh spots
    test = bench.load_spots()
    shard = tmp_path / "train-0.jsonl"
    shard.write_text("\n".join(json.dumps(dict(s, hero=list(reversed(s["hero"])))) for s in test) + "\n")
    out = tmp_path / "ref.json"
    baseline.main(["--train", str(shard), "--out", str(out)])
    row = json.loads(out.read_text())
    assert row["train_spots"]["kept"] == 200 and 0.5 < row["conditions"]["read"]["accuracy"] <= 1
    assert len(baseline.features(test[0])) == row["weights"]


def test_generator_uses_seeds_the_benchmark_does_not():
    src = (ROOT / "bench" / "make_train_spots.mjs").read_text()
    assert "1_000_000 + SHARD" in src and "TEST_SEEDS" in src
    assert subprocess.run(["node", "--check", str(ROOT / "bench" / "make_train_spots.mjs")], check=False).returncode == 0
