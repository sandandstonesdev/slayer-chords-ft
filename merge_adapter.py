"""Zwiń (merge) adapter LoRA do wag bazowych i zapisz pelny checkpoint.

Po merge: brak modulow LoRA, zwykle state_dict — dziala z generate.py/bench.py
(traktowany jak --mode full) i moze sluzyc jako baza do kolejnego etapu.

Uzycie:
  python merge_adapter.py --adapter outputs/necronomicon_lora/last.pt --out outputs/necronomicon_merged.pt
"""
import argparse
from pathlib import Path

import torch
from lora import LoRALinear

from slayer_common import load_base_110


def merge_inplace(model):
    """Dla kazdego LoRALinear: wloz B@A*scaling do wagi bazowej i zdejmij wrapper."""
    import torch.nn as nn
    merged = 0
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            delta = (module.B @ module.A) * module.scaling
            base = module.base
            with torch.no_grad():
                base.weight.data += delta.to(base.weight.dtype)
            parent_name, leaf = name.rsplit(".", 1)
            setattr(model.get_submodule(parent_name), leaf, base)
            merged += 1
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # wczytuj w fp32, zeby delta nie tracic precyzji przy dodawaniu do bf16
    model, _, folder = load_base_110(device=device, dtype=torch.float32)
    from lora import inject
    payload = torch.load(args.adapter, map_location=device, weights_only=False)
    r = int(payload.get("lora_rank", 32)); a = int(payload.get("lora_alpha", 32))
    inject(model, r, a, 0.0, ["qkv", "proj", "mlp.gate", "mlp.up", "mlp.down"])
    adapters = payload.get("adapters", payload)
    n = model.load_state_dict(adapters, strict=False)
    loaded = len([k for k in adapters if any(k == pn for pn, _ in model.named_parameters())])
    print(f"adapter: {loaded} tensorow z {args.adapter}")
    merged = merge_inplace(model)
    print(f"zmergowanych warstw: {merged}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"step": payload.get("step"), "mode": "full",
                "base": "SlayerLab/Slayer1B-1.10-checkpoints@step-21450 + " + Path(args.adapter).name,
                "model": {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}},
               out)
    print("zapisano", out)


if __name__ == "__main__":
    main()
