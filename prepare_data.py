"""Tokenize your data into training-ready arrays.

CPT  (continued pretraining): data/cpt_train.jsonl with {"text": "..."} per line
      -> data/cpt_{train,val}.npz   (uint32 token stream, doc boundaries = EOS 0)

SFT  (supervised fine-tuning): data/sft_train.jsonl with {"prompt": "...", "response": "..."}
      -> data/sft_{train,val}.npz  (tokens, prompt_len; labels are derived at train time)

Usage:
  python prepare_data.py --task cpt --in data/cpt_train.jsonl --val-frac 0.05
  python prepare_data.py --task sft --in data/sft_train.jsonl --val-frac 0.05
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

from slayer_common import load_base_110, load_tokenizer, ids_of

EOS = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["cpt", "sft"], required=True)
    ap.add_argument("--in", dest="inp", required=True, help="input JSONL")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    random.seed(args.seed)
    from slayer_common import _download_folder, BASES
    folder = _download_folder(BASES["1.10"])
    tok = load_tokenizer(folder)

    rows = [json.loads(l) for l in open(args.inp, encoding="utf-8") if l.strip()]
    random.shuffle(rows)
    n_val = max(1, int(len(rows) * args.val_frac)) if len(rows) > 1 else 0
    splits = {"val": rows[:n_val], "train": rows[n_val:]}
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True, parents=True)

    for split, data in splits.items():
        if args.task == "cpt":
            stream = []
            for r in data:
                stream += [EOS] + ids_of(tok, r["text"]) + [EOS]
            np.savez_compressed(out / f"cpt_{split}.npz", tokens=np.array(stream, dtype=np.uint32))
            print(f"cpt_{split}: {len(data)} docs, {len(stream):,} tokens")
        else:
            tokens_all, plen_all = [], []
            for r in data:
                p = [EOS] + ids_of(tok, r["prompt"])
                resp = ids_of(tok, r["response"]) + [EOS]
                tokens_all.append(np.array(p + resp, dtype=np.int32))
                plen_all.append(len(p))
            if tokens_all:
                # ragged-safe: sekwencje roznych dlugosci jako object array
                # (train.py/bench.py czytaja z allow_pickle=True)
                np.savez_compressed(out / f"sft_{split}.npz",
                                    tokens=np.array(tokens_all, dtype=object),
                                    prompt_len=np.array(plen_all, dtype=np.int32))
            print(f"sft_{split}: {len(tokens_all)} examples")


if __name__ == "__main__":
    main()
