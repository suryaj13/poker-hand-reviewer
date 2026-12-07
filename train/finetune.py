"""Fine-tune a small open language model to make the river call-or-fold decision.

The labels come from max-exploit: every training spot has the exact EV of calling against the
opponent bot's real range, so "call" or "fold" is a fact, not an opinion. The model sees the same
three prompt styles the benchmark uses (history / facts / read) and learns to answer with
{"action": "call"} or {"action": "fold"}. It is then scored on the 200 test spots, which it never
trained on, next to the same model before training.

    python train/finetune.py --train 'data/train-*.jsonl' --base HuggingFaceTB/SmolLM2-135M-Instruct

Uses a GPU when there is one. On a free CI machine's CPU it is far too slow to be useful (the first
run managed 176 examples in four hours), so train on a GPU. `--smoke` swaps in a tiny random model and tokenizer built on the spot, to test the
plumbing without downloading anything (its scores mean nothing).
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load
from handreview import bench

ANSWER = {"call": '{"action": "call"}', "fold": '{"action": "fold"}'}


def chat(tok, prompt: str, answer: str | None = None) -> tuple[list[int], int]:
    """Token ids for one exchange and where the answer starts (everything before it is not scored)."""
    head = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    head_ids = tok(head, add_special_tokens=False)["input_ids"]
    if answer is None:
        return head_ids, len(head_ids)
    tail_ids = tok(answer, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return head_ids + tail_ids, len(head_ids)


def balanced_order(spots: list[dict], n: int, rng: random.Random) -> list[dict]:
    """n spots drawn evenly from every (opponent, right answer) cell, like the test set's mix."""
    cells: dict[tuple, list[dict]] = {}
    for s in spots:
        cells.setdefault((s["villain"], s["best"]), []).append(s)
    for v in cells.values():
        rng.shuffle(v)
    keys, out, i = sorted(cells), [], 0
    while len(out) < n:
        k = keys[i % len(keys)]
        out.append(cells[k][(i // len(keys)) % len(cells[k])])
        i += 1
    rng.shuffle(out)
    return out


def batches(tok, spots: list[dict], batch: int, rng: random.Random):
    for i in range(0, len(spots), batch):
        rows = [chat(tok, bench.prompt(s, rng.choice(bench.CONDITIONS)), ANSWER[s["best"]]) for s in spots[i:i + batch]]
        width = max(len(ids) for ids, _ in rows)
        ids = torch.full((len(rows), width), tok.pad_token_id)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        labels = torch.full((len(rows), width), -100)
        for r, (seq, start) in enumerate(rows):
            ids[r, :len(seq)] = torch.tensor(seq)
            mask[r, :len(seq)] = 1
            labels[r, start:len(seq)] = torch.tensor(seq[start:])
        yield ids, mask, labels


class LocalLLM:
    """The benchmark's model interface (prompt in, text out) around a model in this process."""

    def __init__(self, tok, model, max_new_tokens: int):
        self.tok, self.model, self.max_new_tokens = tok, model, max_new_tokens
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0}

    @torch.no_grad()
    def __call__(self, prompt: str) -> str:
        ids, _ = chat(self.tok, prompt)
        out = self.model.generate(torch.tensor([ids], device=self.model.device), max_new_tokens=self.max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id)
        new = out[0, len(ids):].cpu()
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += len(ids)
        self.usage["completion_tokens"] += len(new)
        return self.tok.decode(new, skip_special_tokens=True)


def smoke_model():
    """A tiny random GPT-2 and a tokenizer trained on a few prompts: no download, no meaning."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    raw = Tokenizer(models.BPE(unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    text = [bench.prompt(s, c) for s in bench.load_spots()[:40] for c in bench.CONDITIONS] + list(ANSWER.values())
    raw.train_from_iterator(text, trainers.BpeTrainer(vocab_size=600, special_tokens=["<unk>", "<pad>", "<eos>"],
                                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}\n{% endfor %}{% if add_generation_prompt %}Answer: {% endif %}"
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_positions=1024, n_embd=48, n_layer=2, n_head=2,
                                       pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id))
    return tok, model


def evaluate(name: str, note: str, llm: LocalLLM, spots: list[dict], out_dir: Path, limit: int) -> dict:
    if limit:
        seen: dict[str, int] = {}
        spots = [s for s in spots if (seen.__setitem__(s["villain"], seen.get(s["villain"], 0) + 1) or seen[s["villain"]] <= limit)]
    res = bench.run_model(name, llm, spots, out_dir=out_dir, log=lambda m: print(m, flush=True))
    path = out_dir / ("".join(c if c.isalnum() else "-" for c in name).strip("-") + ".json")
    res["note"] = note
    path.write_text(json.dumps(res, indent=1) + "\n")
    for cond, s in res["conditions"].items():
        print(f"{name} [{cond}] correct {s['accuracy']:.1%}, {s['ev_loss_bb']:.2f} bb lost, {s['no_answer']} unanswered", flush=True)
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", required=True, help="glob of training .jsonl shards")
    ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--name", default="", help="leaderboard name for the tuned model (default: from --base)")
    ap.add_argument("--samples", type=int, default=20000, help="training examples to draw (balanced)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--minutes", type=float, default=0, help="stop training after this long, 0 = no limit")
    ap.add_argument("--eval-limit", type=int, default=0, help="only N test spots per opponent (quick check)")
    ap.add_argument("--skip-before", action="store_true", help="do not score the untuned model")
    ap.add_argument("--out", default="bench/results")
    ap.add_argument("--save", default="", help="directory to save the tuned model in")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out_dir = Path(args.out)
    test = bench.load_spots()
    train, counts = load([Path(p) for p in glob.glob(args.train)], test)
    print("training spots:", counts, flush=True)

    if args.smoke:
        tok, model = smoke_model()
        short = "smoke-test"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.base)
        model = AutoModelForCausalLM.from_pretrained(args.base)
        short = args.base.split("/")[-1]
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    params = sum(p.numel() for p in model.parameters())
    size = f"{params / 1e6:.0f}M parameters"
    print(f"{short}: {size}, on {device}, {torch.get_num_threads()} threads", flush=True)

    if not args.skip_before:
        model.eval()
        evaluate(f"local:{short} (before training)", f"{size}, runs locally, untuned",
                 LocalLLM(tok, model, 48), test, out_dir, args.eval_limit)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    order = balanced_order(train, args.samples, rng)
    steps = (len(order) + args.batch - 1) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps, 3), pct_start=max(0.05, 2 / max(steps, 3)))
    start, seen, running = time.monotonic(), 0, None
    for step, (ids, mask, labels) in enumerate(batches(tok, order, args.batch, rng), 1):
        ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        seen += len(ids)
        running = loss.item() if running is None else 0.95 * running + 0.05 * loss.item()
        elapsed = (time.monotonic() - start) / 60
        if step % 25 == 0 or step == steps:
            print(f"step {step}/{steps}  loss {running:.4f}  {seen} examples  {elapsed:.1f} min", flush=True)
        if args.minutes and elapsed > args.minutes:
            print(f"time budget reached after {seen} examples", flush=True)
            break

    model.eval()
    name = args.name or f"local:{short} + poker fine-tune"
    note = f"{size}, runs locally, fine-tuned on {seen:,} examples from {counts['kept']:,} solver-labelled spots"
    res = evaluate(name, note, LocalLLM(tok, model, 12), test, out_dir, args.eval_limit)
    res["training"] = {"base": args.base, "parameters": params, "examples": seen, "train_spots": counts,
                       "minutes": round((time.monotonic() - start) / 60, 1), "final_loss": running}
    path = out_dir / ("".join(c if c.isalnum() else "-" for c in name).strip("-") + ".json")
    path.write_text(json.dumps(res, indent=1) + "\n")
    if args.save:
        model.save_pretrained(args.save)
        tok.save_pretrained(args.save)


if __name__ == "__main__":
    main()
