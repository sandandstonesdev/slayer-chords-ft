"""Simple local benchmarks: held-out perplexity + generation dump, base vs fine-tuned.

Usage:
  python bench.py --task sft --val data/sft_val.npz                     # base only
  python bench.py --task sft --val data/sft_val.npz \
      --ckpt outputs/sft_lora/last.pt --name sft_lora                    # base vs tuned
  python bench.py --task cpt --val data/cpt_val.npz --context 1024

Prints a comparison table and appends a row to bench/results.jsonl.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from slayer_common import load_base_110, load_tokenizer
from train import sft_batch  # reuse the exact label convention

EOS, PAD = 0, 0


def adapter_on(model):
    return any(isinstance(m, torch.nn.Module) and getattr(m, "scaling", 1.0) for m in model.modules())


@torch.no_grad()
def ppl_eval(model, task, val, context, device, max_batches=24):
    model.eval()
    ces = []
    if task == "cpt":
        s = val.astype(np.int64)
        n = context + 1
        nb = min(max_batches, max(1, (len(s) - n) // n))
        for i in range(nb):
            win = torch.tensor(s[i * n:(i + 1) * n][None, :], device=device)
            with torch.autocast(device, dtype=torch.bfloat16):
                logits, _ = model(win[:, :-1])
            ces.append(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                       win[:, 1:].reshape(-1)).item())
    else:
        tokens, plens = val
        nb = min(max_batches, len(tokens))
        rng = np.random.default_rng(0)
        for i in range(nb):
            x, y = sft_batch(tokens[i:i + 1], plens[i:i + 1], 1, rng, device)
            with torch.autocast(device, dtype=torch.bfloat16):
                logits, _ = model(x)
            ces.append(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                       y.reshape(-1), ignore_index=-100).item())
    ce = float(np.mean(ces))
    return ce, math.exp(min(ce, 20))


def with_lora_disabled(model, fn):
    """Evaluate the frozen parent without copying weights (scaling=0 trick)."""
    from lora import LoRALinear
    mods = [m for m in model.modules() if isinstance(m, LoRALinear)]
    scales = [m.scaling for m in mods]
    try:
        for m in mods:
            m.scaling = 0.0
        return fn()
    finally:
        for m, s in zip(mods, scales):
            m.scaling = s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["cpt", "sft"], required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--name", default="run")
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--max-batches", type=int, default=24)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    z = np.load(args.val, allow_pickle=True)   # SFT tokens = object array
    val = z["tokens"].astype(np.int64) if args.task == "cpt" else (
        z["tokens"].astype(np.int64), z["prompt_len"].astype(np.int64))

    model, _, folder = load_base_110(device=device)
    tok = load_tokenizer(folder)

    ev = lambda: ppl_eval(model, args.task, val, args.context, device, args.max_batches)

    # 1) parent first, on the pristine base weights
    base_ce, base_ppl = ev()

    has_adapter = False
    if args.ckpt:
        payload = torch.load(args.ckpt, map_location=device, weights_only=False)
        if payload.get("mode") == "lora":
            from lora import inject
            r = int(payload.get("lora_rank", 32)); a = int(payload.get("lora_alpha", 32))
            inject(model, r, a, 0.0, ["qkv", "proj", "mlp.gate", "mlp.up", "mlp.down"])
            model.load_state_dict(payload["adapters"], strict=False)
            has_adapter = True
        else:
            model.load_state_dict({k: v.to(device, torch.bfloat16)
                                   for k, v in payload["model"].items()}, strict=True)

    # 2) the fine-tuned model
    run_ce, run_ppl = ev()

    rows = [{"model": "parent (Slayer1B-1.10 step-21450)", "ce": round(base_ce, 4), "ppl": round(base_ppl, 2)},
            {"model": args.name + (" (lora)" if has_adapter else " (full)"),
             "ce": round(run_ce, 4), "ppl": round(run_ppl, 2)}]
    delta = run_ce - base_ce
    print("\n== held-out", args.task, "==")
    print(f"{'model':45s} {'CE':>8s} {'PPL':>8s}")
    for r in rows:
        print(f"{r['model']:45s} {r['ce']:8.4f} {r['ppl']:8.2f}")
    print(f"delta CE = {delta:+.4f}  ({'improvement' if delta < 0 else 'regression'} on held-out data)")

    out = Path("bench/results.jsonl")
    out.parent.mkdir(exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"task": args.task, "val": args.val, "ckpt": args.ckpt,
                            "name": args.name, "base_ce": base_ce, "run_ce": run_ce,
                            "base_ppl": base_ppl, "run_ppl": run_ppl,
                            "delta_ce": delta}) + "\n")
    print("appended to bench/results.jsonl")


if __name__ == "__main__":
    main()
