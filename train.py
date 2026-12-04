"""Fine-tune Slayer1B locally: full fine-tune or LoRA, CPT or SFT.

Examples
--------
# LoRA SFT (recommended start, ~10 GB VRAM):
python train.py --mode lora --task sft --train data/sft_train.npz --val data/sft_val.npz \
    --out outputs/sft_lora

# Full fine-tune CPT (~17-20 GB VRAM, act-ckpt on):
python train.py --mode full --task cpt --train data/cpt_train.npz --val data/cpt_val.npz \
    --lr 3e-5 --micro-batch 2 --out outputs/cpt_full

Conventions (from the official tutorials):
- EOS id 0 starts and ends every document/prompt; id 0 is end-of-text.
- SFT: prompt tokens get label -100 (context only), response + final EOS supervised.
- Batches are right-padded; pad labels are -100 and causality makes pad tail loss-free.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from lora import inject, adapter_state, LoRALinear

from slayer_common import load_base_110, load_tokenizer

EOS = 0
PAD = 0


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["lora", "full"], required=True)
    ap.add_argument("--task", choices=["cpt", "sft"], required=True)
    ap.add_argument("--train", required=True, help=".npz from prepare_data.py")
    ap.add_argument("--val", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--micro-batch", type=int, default=8, help="sequences per forward")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-4 lora / 3e-5 full")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--eval-every", type=int, default=100, help="optimizer steps")
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--init-adapter", default=None,
                   help="sciezka do .pt z adapterem (np. CPT) — trening kontynuuje z tych wag")
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--log", default=None, help="also append metrics to this JSONL")
    return ap.parse_args()


def cosine_lr(step, total, warmup, base_lr, min_ratio):
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


def load_data(path, task):
    z = np.load(path, allow_pickle=True)   # SFT tokens = object array (sekwencje ragged)
    if task == "cpt":
        return z["tokens"].astype(np.int64)
    return z["tokens"], z["prompt_len"].astype(np.int64)


def cpt_batches(stream, context, bs, rng):
    n = context + 1
    starts = list(range(0, max(1, len(stream) - n), n))
    while True:
        idx = rng.permutation(len(starts))[:bs]
        win = np.stack([stream[starts[i]:starts[i] + n] for i in idx])
        yield torch.from_numpy(win)


def sft_batch(tokens, plens, bs, rng, device):
    idx = rng.choice(len(tokens), size=bs, replace=len(tokens) < bs)
    seq = tokens[list(idx)]
    pl = plens[list(idx)]
    L = max(len(s) for s in seq)
    x = torch.full((bs, L), PAD, dtype=torch.long)
    y = torch.full((bs, L), -100, dtype=torch.long)
    for j, (s, p) in enumerate(zip(seq, pl)):
        x[j, :len(s)] = torch.from_numpy(s)
        tgt = s[1:]
        y[j, :len(tgt)] = torch.from_numpy(tgt)
        y[j, :p - 1] = -100            # prompt tokens: context only
        # y[j, len(s)-1] is EOS after response -> supervised (teach ending)
    return x.to(device), y.to(device)


def main():
    args = get_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "Slayer1B fine-tuning needs a CUDA GPU"
    lr = args.lr if args.lr is not None else (1e-4 if args.mode == "lora" else 3e-5)

    # LoRA: bf16 base + fp32 adapters (official convention). Full: fp32 master weights
    # (AdamW fp32, ~17 GB VRAM with act-ckpt) + bf16 autocast compute.
    dtype = torch.bfloat16 if args.mode == "lora" else torch.float32
    model, cfg, folder = load_base_110(device=device, dtype=dtype)
    tok = load_tokenizer(folder)
    model.head.weight = model.tok.weight  # tied (already tied via config; idempotent)

    if args.mode == "lora":
        names = inject(model, args.lora_rank, args.lora_alpha, args.lora_dropout,
                      ["qkv", "proj", "mlp.gate", "mlp.up", "mlp.down"])
        print(f"LoRA injected into {len(names)} linears")
        if args.init_adapter:
            # Kontynuacja z istniejacym adapterem (np. SFT po CPT):
            # wczytujemy stan adaptera; wymaga tego samego ranku/cofound,
            # optimizer startuje swiezy (klucz != rank zglosi brak wczytania).
            payload = torch.load(args.init_adapter, map_location=device, weights_only=False)
            adapters = payload.get("adapters", payload)
            missing, unexpected = model.load_state_dict(adapters, strict=False)
            loaded = [k for k in adapters if k in {n for n, _ in model.named_parameters()}]
            print(f"init_adapter: {len(loaded)} tensorow wczytanych z {args.init_adapter}"
                  f" (mode={payload.get('mode', '?')}, step={payload.get('step', '?')})")
            if not loaded:
                raise SystemExit("adapter nie pasuje (inny rank/targets?) — sprawdz --lora-rank")
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        model.requires_grad_(True)
        params = [p for p in model.parameters() if p.requires_grad]
        if getattr(model, "config", None) is not None and hasattr(model.config, "act_ckpt"):
            model.config.act_ckpt = True
    print(f"trainable parameters: {sum(p.numel() for p in params):,}")

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    rng = np.random.default_rng(args.seed)

    # ---- data
    if args.task == "cpt":
        stream = load_data(args.train, "cpt")
        steps_per_epoch = max(1, len(stream) // ((args.context + 1) * args.micro_batch * args.grad_accum))
        gen = cpt_batches(stream, args.context, args.micro_batch, rng)
        val_stream = load_data(args.val, "cpt") if args.val else None
    else:
        tokens, plens = load_data(args.train, "sft")
        steps_per_epoch = max(1, len(tokens) // (args.micro_batch * args.grad_accum))
        val_data = load_data(args.val, "sft") if args.val else None

    total_steps = int(steps_per_epoch * args.epochs)
    warmup = max(1, int(total_steps * args.warmup_frac))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(args.log, "a", encoding="utf-8") if args.log else None

    def eval_ce():
        model.eval()
        losses, ntok = [], 0
        with torch.no_grad():
            if args.task == "cpt":
                s = val_stream if val_stream is not None else stream
                n = args.context + 1
                nb = min(8, max(1, (len(s) - n) // n))
                for i in range(nb):
                    win = torch.tensor(s[i * n:(i + 1) * n][None, :], device=device)
                    with torch.autocast(device, dtype=torch.bfloat16):
                        logits, _ = model(win[:, :-1])
                    losses.append(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                                  win[:, 1:].reshape(-1)).item())
                    ntok += n
            else:
                vt, vp = val_data if val_data is not None else (tokens, plens)
                nb = min(16, len(vt))
                for i in range(nb):
                    x, y = sft_batch(vt[i:i + 1], vp[i:i + 1], 1, np.random.default_rng(0), device)
                    with torch.autocast(device, dtype=torch.bfloat16):
                        logits, _ = model(x)
                    losses.append(F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                                  y.reshape(-1), ignore_index=-100).item())
                    ntok += 1
        model.train()
        return float(np.mean(losses)) if losses else float("nan")

    print(f"total optimizer steps: {total_steps} (warmup {warmup}), device {device}")
    model.train()
    t0 = time.time()
    ema, step, micro = None, 0, 0
    run_loss = 0.0
    while step < total_steps:
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, total_steps, warmup, lr, args.min_lr_ratio)
        if args.task == "cpt":
            win = next(gen)   # cpt_batches oddaje CPU Tensor (konwencja jak sft_batch)
            x, y = win[:, :-1].to(device), win[:, 1:].to(device)
        else:
            x, y = sft_batch(tokens, plens, args.micro_batch, rng, device)
        with torch.autocast(device, dtype=torch.bfloat16):
            logits, _ = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                    y.reshape(-1), ignore_index=-100) / args.grad_accum
        if not torch.isfinite(loss):
            raise ValueError("non-finite loss — check data/labels")
        loss.backward()
        run_loss += loss.item()
        micro += 1
        if micro % args.grad_accum:
            continue
        torch.nn.utils.clip_grad_norm_(params, args.grad_clip, error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        train_ce = run_loss / args.grad_accum  # mean over the accumulation window
        ema = train_ce if ema is None else 0.95 * ema + 0.05 * train_ce
        run_loss = 0.0
        if step % 10 == 0 or step == total_steps:
            msg = {"step": step, "lr": opt.param_groups[0]["lr"], "train_ce": round(train_ce, 4),
                   "ema": round(ema, 4), "elapsed_s": round(time.time() - t0, 1)}
            print(msg)
            if logf:
                logf.write(json.dumps(msg) + "\n")
                logf.flush()
        if args.val and (step % args.eval_every == 0 or step == total_steps):
            vce = eval_ce()
            print({"step": step, "val_ce": round(vce, 4), "val_ppl": round(math.exp(min(vce, 20)), 2)})
            if logf:
                logf.write(json.dumps({"step": step, "val_ce": vce}) + "\n")
                logf.flush()
        if step % args.save_every == 0 or step == total_steps:
            save(model, args, out / "last", step, folder)
    save(model, args, out / "last", step, folder)
    print("done")


def save(model, args, path: Path, step, folder):
    path = path.with_suffix(".pt")
    payload = {"step": step, "mode": args.mode, "task": args.task,
               "base": "SlayerLab/Slayer1B-1.10-checkpoints@step-21450",
               "tokenizer_sha256": None}
    if args.mode == "lora":
        payload["adapters"] = adapter_state(model)
        # rank/alpha w payloadu: bench/generate/merge nie musza zgadywac 32/32
        payload["lora_rank"] = args.lora_rank
        payload["lora_alpha"] = args.lora_alpha
    else:
        payload["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(payload, path)
    print("saved", path)


if __name__ == "__main__":
    main()
