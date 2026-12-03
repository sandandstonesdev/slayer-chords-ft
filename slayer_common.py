"""Shared loading utilities for Slayer1B fine-tuning (bases 1.10 and 1.09).

Mirrors the pinned conventions of the official tutorials:
- SHA256-verified checkpoints
- native GPT class from the released trainer file (no transformers)
- bf16 weights + torch.autocast for training
- act_ckpt / loss_chunk config switches, as used by tutorials/runtime/common.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

BASES = {
    # Final 1.10 weights: complete package in the checkpoints repo.
    "1.10": {
        "archive_repo": "SlayerLab/Slayer1B-1.10-checkpoints",
        "archive_revision": "0d58660fa0e0e3498ad1f615f7a60f632cdd3698",
        "folder": "step-21450",
        "sha256_model": "30af25a46303786c7cfb185bb5ec25facc536690bbfcec32ccc1879870f52d24",
    },
    # The tutorial-pinned 1.09 checkpoint (wagi_45000.pt), fallback/reference.
    "1.09": {
        "archive_repo": "SlayerLab/Slayer1B-1.09-checkpoints",
        "archive_revision": "33d2faef5ee09de7baa2feb65131e8e9e2c0c008",
        "checkpoint": "wagi_45000.pt",
        "model_repo": "SlayerLab/Slayer1B-1.09",
        "trainer_revision": "58d8f359c1fdd887f1b7344ec52c5511c111f790",
    },
}

TOKENIZER_SHA256 = "0640d3bd3674d7a6e59c540d945a2ad275a12e1bcaeb6007c37a90751f9815dd"


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _download_folder(base: dict) -> Path:
    """Download the complete 1.10 step package (config, tokenizer, loader, model code, weights)."""
    local = {}
    for fname in ("config.json", "tokenizer.json", "load_slayer.py", "train_gpt_ref_r23.py",
                  "model.safetensors", "SHA256SUMS"):
        local[fname] = Path(hf_hub_download(
            base["archive_repo"], f"{base['folder']}/{fname}", revision=base["archive_revision"]))
    return {k: v.parent / base["folder"] for k, v in local.items()}["config.json"].parent


def load_base_110(device: str = "cuda", dtype=torch.bfloat16):
    """Load Slayer1B-1.10 step-21450 with SHA verification. Returns (model, cfg, folder)."""
    base = BASES["1.10"]
    folder = _download_folder(base)
    if _sha256(folder / "model.safetensors") != base["sha256_model"]:
        raise ValueError("model.safetensors SHA256 mismatch — do not train on this download")
    cfg = json.loads((folder / "config.json").read_text())
    cfg_ns = SimpleNamespace(**cfg)
    cfg_ns.act_ckpt = True   # activation checkpointing on by default for fine-tuning
    cfg_ns.loss_chunk = 0    # chunked loss off; we compute CE ourselves
    spec = importlib.util.spec_from_file_location("slayer_native_110", folder / "train_gpt_ref_r23.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with torch.device("meta"):
        model = mod.GPT(cfg_ns.vocab, cfg_ns.n_layer, cfg_ns.n_embd, cfg_ns.n_head, cfg_ns.block, cfg_ns)
    sd = load_file(str(folder / "model.safetensors"))
    for dst, src in cfg.get("tied_weights", {}).items():
        sd.setdefault(src, sd[dst])
    model.load_state_dict(sd, strict=True, assign=True)
    model = model.to(device=device, dtype=dtype)
    return model, cfg_ns, folder


def load_base_109(recipe_path: str, device: str = "cuda"):
    """Load the tutorial-pinned 1.09 checkpoint via the official tutorials/runtime/common.py."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent / "runtime"))
    from common import load_base
    recipe = json.loads(Path(recipe_path).read_text())
    return load_base(recipe, device)


def load_tokenizer(folder: Path):
    from tokenizers import Tokenizer
    tok_path = Path(folder) / "tokenizer.json"
    if _sha256(tok_path) != TOKENIZER_SHA256:
        raise ValueError("tokenizer.json SHA256 mismatch")
    return Tokenizer.from_file(str(tok_path))


def ids_of(tokenizer, text: str):
    return tokenizer.encode(text, add_special_tokens=False).ids
