"""Generate from the base or fine-tuned Slayer1B.

Usage:
  python generate.py --prompts bench/prompts.txt                    # base model
  python generate.py --ckpt outputs/sft_lora/last.pt --prompts bench/prompts.txt
  python generate.py --ckpt outputs/cpt_full/last.pt --temp 0.7    # full fine-tune
"""
import argparse
from pathlib import Path

import torch

from lora import LoRALinear
from slayer_common import load_base_110, load_tokenizer

try:                       # opcjonalnie: kara powtorzen z sampling.py projektu
    from sampling import penalize_repetition
except ImportError:
    def penalize_repetition(logits, token_ids, penalty=1.0, first_text_id=6):
        return logits

EOS = 0


@torch.no_grad()
def sample(model, tok, prompt, max_new_tokens, temp, top_p, seed, device, rep_penalty=1.0):
    torch.manual_seed(seed)
    ids = [EOS] + tok.encode(prompt, add_special_tokens=False).ids
    out = []
    for _ in range(max_new_tokens):
        with torch.autocast(device, dtype=torch.bfloat16):
            logits, _ = model(torch.tensor([ids], device=device))
        p = logits[0, -1].float()
        if rep_penalty and rep_penalty > 1.0:
            p = penalize_repetition(p.clone(), ids, penalty=rep_penalty)
        if temp <= 0:
            t = int(p.argmax())
        else:
            p = (p / temp).softmax(-1)
            if top_p < 1.0:
                sp, si = p.sort(descending=True)
                cum = sp.cumsum(0)
                sp[cum - sp > top_p] = 0
                p = sp.scatter(0, si, sp)
            t = int(torch.multinomial(p, 1))
        ids.append(t)
        out.append(t)
        if t == EOS:
            break
    return tok.decode(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="adapter (.pt from train.py) or full save")
    ap.add_argument("--prompts", required=True, help="text file: one prompt per line")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--rep-penalty", type=float, default=1.0,
                    help="sign-aware kara powtorzen (sampling.py); >1 zmniejsza petlanie")
    ap.add_argument("--out", default=None)
    ap.add_argument("--prompts-format", choices=["lines", "blocks"], default="lines",
                    help="lines: 1 prompt na linie; blocks: bloki rozdzielone linia '===' "
                         "(prompty wielolinijkowe, verbatim)")
    args = ap.parse_args()

    if not Path(args.prompts).is_file():
        raise SystemExit(f"brak pliku promptow: {args.prompts} "
                          "(demo CPT: bench/prompts_smoke_cpt.txt; demo SFT: bench/prompts_smoke.txt)")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, folder = load_base_110(device=device)
    tok = load_tokenizer(folder)
    payload = None
    if args.ckpt:
        payload = torch.load(args.ckpt, map_location=device, weights_only=False)
        if payload.get("mode") == "lora":
            from lora import inject
            r = int(payload.get("lora_rank", 32)); a = int(payload.get("lora_alpha", 32))
            inject(model, r, a, 0.0, ["qkv", "proj", "mlp.gate", "mlp.up", "mlp.down"])
            missing = model.load_state_dict(payload["adapters"], strict=False)
            print("adapter loaded")
        else:
            model.load_state_dict({k: v.to(device, torch.bfloat16)
                                   for k, v in payload["model"].items()}, strict=True)
            print("full fine-tune loaded")
    model.eval()

    if args.prompts_format == "blocks":
        raw = Path(args.prompts).read_text(encoding="utf-8")
        blocks, cur = [], []
        for ln in raw.split("\n"):
            if ln.strip() == "===":
                if cur and cur[-1] == "":
                    cur.pop()   # sztuczny element z \n przed separatorem
                blocks.append("\n".join(cur) + "\n" if cur else "")
                cur = []
            else:
                cur.append(ln)
        blocks.append("\n".join(cur))
        prompts = [b for b in blocks if b.strip()]
    else:
        prompts = [l.rstrip("\n") for l in open(args.prompts, encoding="utf-8") if l.strip()]
    lines = []
    for i, p in enumerate(prompts):
        text = sample(model, tok, p, args.max_new_tokens, args.temp, args.top_p,
                      args.seed + i, device, rep_penalty=args.rep_penalty)
        lines.append(f"=== PROMPT {i + 1}\n{p}\n--- RESPONSE\n{text}\n")
        print(lines[-1])
    if args.out:
        Path(args.out).write_text("\n".join(lines), encoding="utf-8")
        print("written", args.out)


if __name__ == "__main__":
    main()
