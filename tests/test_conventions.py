"""Offline sanity checks for the fine-tuning conventions (no GPU, no weights).

Run:  python tests/test_conventions.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from train import sft_batch, cpt_batches, cosine_lr  # noqa: E402


def test_sft_labels():
    # prompt=[0,5,6,7], response=[10,11,12,0]
    tokens = np.array([[0, 5, 6, 7, 10, 11, 12, 0]], dtype=np.int64)
    plens = np.array([4], dtype=np.int64)
    x, y = sft_batch(tokens, plens, 1, np.random.default_rng(0), "cpu")
    assert y[0, :3].tolist() == [-100, -100, -100], "prompt tokens must be ignored"
    assert y[0, 3].item() == 10, "first response token must be supervised"
    assert y[0, 6].item() == 0, "final EOS must be supervised"
    assert x.shape == y.shape
    print("OK  sft labels: prompt -100, response+EOS supervised")


def test_sft_padding():
    # ragged-safe jak w prepare_data: sekwencje roznych dlugosci jako object array (npz SFT)
    tokens = np.array([np.array([0, 5, 6, 7, 10, 0], dtype=np.int64),
                       np.array([0, 3, 4, 5, 6, 7, 8, 9, 10, 0], dtype=np.int64)],
                      dtype=object)
    plens = np.array([4, 3], dtype=np.int64)
    x, y = sft_batch(tokens, plens, 2, np.random.default_rng(0), "cpu")
    assert x.shape[1] == 10, "right-pad to batch max"
    assert (y[0, 7:] == -100).all(), "pad tail ignored"
    print("OK  sft padding: right-pad, pad labels -100")


def test_cpt_windows():
    stream = np.arange(2050, dtype=np.int64)   # load_data("cpt") oddaje int64 — fixture 1:1
    g = cpt_batches(stream, 128, 2, np.random.default_rng(0))
    w = next(g)
    assert w.shape == (2, 129)
    assert torch.is_tensor(w), "cpt_batches oddaje Tensor (pętla treningowa robi .to(device), nie from_numpy)"
    assert w.dtype == torch.int64, "okna int64 (indeksy embeddingow)"
    print("OK  cpt windows: context+1 per window, Tensor int64")


def test_cosine():
    lr = 1e-4
    assert abs(cosine_lr(0, 100, 5, lr, 0.1) - lr / 5) < 1e-9
    assert abs(cosine_lr(5, 100, 5, lr, 0.1) - lr) < 1e-12
    assert abs(cosine_lr(100, 100, 5, lr, 0.1) - lr * 0.1) < 1e-12
    assert all(cosine_lr(s, 100, 5, lr, 0.1) >= lr * 0.1 - 1e-12 for s in range(101)), "never below min_lr"
    print("OK  lr schedule: warmup, cosine, min_lr_ratio floor")


if __name__ == "__main__":
    test_sft_labels()
    test_sft_padding()
    test_cpt_windows()
    test_cosine()
    print("\nall conventions tests passed")
