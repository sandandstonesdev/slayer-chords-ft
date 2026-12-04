#!/usr/bin/env python
"""run_smoke.py — skryptowy odpowiednik notebooks/pipeline_chords_smoke.ipynb.

Smoke E2E w minuty: kazde ogniwo pipeline'u po kolei, ale na skale mini
(~19 krokow CPT, ~9 krokow SFT). Dziala lokalnie (GPU) i na vast.ai —
czysto wzgledne sciezki, te same konwencje co run_full.py (LoRA r32/alpha32,
split robi prepare_data, seed 21450).

Etapy (kolejnosc kanoniczna):
  setup -> data -> cpt -> bench1 -> sft -> demo

NIE dotyka zbiorow ZAMKNIETYCH sft_eval_seen/unseen — to zaszczyt etapu eval
w run_full.py (test palony RAZ). Smoke uzywa wylacznie prompty TRENINGOWE.

Bramki (hard fail z komunikatem):
  - cpt/sft: "total optimizer steps: N" MUSI byc > 0
  - sft: "init_adapter: 200 tensorow" (rank zgodny z cpt_smoke)
  - cpt: val_ce w logu musi byc (trening doszedl do evalu) i nie-NaN

Uzycie (z roota slayer-chords-ft):
  python run_smoke.py --list                    # lista etapow
  python run_smoke.py --dry-run                 # wypisz komendy (nic nie uruchamia)
  python run_smoke.py                          # smoke E2E (lokalnie albo vast)
  python run_smoke.py --force-retrain           # przelicz mimo istniejacych checkpointow
  python run_smoke.py --stages setup,data       # wybrane etapy

Resume: etapy cpt/sft pomijaja istniejace checkpointy (--force-retrain przelicza).
Notebook (notebooks/pipeline_chords_smoke.ipynb) czytasz, by rozumiec etapy;
skrypt jest tym, co uruchamiasz — 1:1 te same komendy co komorki notebooka.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Windows: przekierowany stdout uzywa locale (cp1250/1252) i drukowanie ogonkow
# pada na UnicodeEncodeError; wymuszamy UTF-8. Na Linux to no-op.
for _s in (sys.stdout, sys.stderr):
    if _s and hasattr(_s, "reconfigure") and (_s.encoding or "").lower() not in ("utf-8", "utf8"):
        _s.reconfigure(encoding="utf-8")

SEED = 21450
RANK, ALPHA = 32, 32
CTX = 512
OUT_CPT = "outputs/cpt_smoke"
LOG_CPT = "outputs/cpt_smoke_log.jsonl"
OUT_SFT = "outputs/sft_smoke"
LOG_SFT = "outputs/sft_smoke_log.jsonl"

STAGES = ["setup", "data", "cpt", "bench1", "sft", "demo"]

ARGS = None  # ustawiane w main()


def banner(msg):
    print(f"\n{'=' * 72}\n=== {msg}\n{'=' * 72}", flush=True)


def sh(cmd, check=True, tail=None):
    """Uruchom komende; wypisz wyjscie (calosc albo ogon). Zwraca stdout."""
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    if ARGS.dry_run:
        return ""
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    out = (r.stdout or "") + (r.stderr or "")
    if tail and out:
        print("\n".join(out.splitlines()[-tail:]), flush=True)
    elif out:
        print(out, flush=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"komenda zakonczona kodem {r.returncode}: {' '.join(cmd)}")
    return r.stdout or ""


def gate(cond, msg):
    if not cond:
        raise RuntimeError(f"BRAMKA: {msg}")


def require(path, msg):
    """Bramka istnienia pliku — pomijana w --dry-run (swiezy klon nie ma outputs/)."""
    if ARGS.dry_run:
        return
    gate((ROOT / path).is_file(), msg)


# ---------------------------------------------------------------- etapy

def stage_setup():
    """checki projektu + CUDA (komorki 0.1/0.2 notebooka smoke)"""
    banner("setup: checki projektu + CUDA")
    checks = {
        "build_chords.py": ROOT / "build_chords.py",
        "prepare_data.py": ROOT / "prepare_data.py",
        "train.py": ROOT / "train.py",
        "bench.py": ROOT / "bench.py",
        "generate.py": ROOT / "generate.py",
        "merge_adapter.py": ROOT / "merge_adapter.py",
        "lora.py": ROOT / "lora.py",
    }
    for name, p in checks.items():
        gate(p.is_file(), f"brak {name} — uruchom z roota slayer-chords-ft")
    src_train = (ROOT / "train.py").read_text(encoding="utf-8")
    gate('payload["lora_rank"]' in src_train, "train.py bez payloadu lora_rank (zla wersja?)")
    gate("--val-frac" in (ROOT / "prepare_data.py").read_text(encoding="utf-8"),
         "prepare_data.py bez --val-frac (zla wersja?)")
    print(f"OK: slayer-chords-ft kompletny | LoRA r{RANK}/a{ALPHA} | seed {SEED}")
    try:
        import torch
        print(f"torch {torch.__version__} | cuda available: {torch.cuda.is_available()}")
    except ImportError:
        print("UWAGA: torch niedostepny — pip install -r requirements.txt")


def stage_data():
    """testy konwencji + build_chords: dane syntetyczne CC0 (komorki 1.1)"""
    banner("data: tests/test_conventions.py + build_chords (CPT + SFT + eval ZAMKNIETY + rights log)")
    sh([sys.executable, "tests/test_conventions.py"])
    sh([sys.executable, "build_chords.py", "--seed", SEED])
    for f in ("cpt_train.jsonl", "sft_train.jsonl", "sft_eval_seen.jsonl",
              "sft_eval_unseen.jsonl", "rights_log.csv"):
        require(f"data/{f}", f"build_chords nie stworzyl data/{f}")


def _train(task, out, log, epochs, micro_batch, init_adapter=None):
    """Trening smoke + bramki steps/init_adapter (komorki 2.2/5.1 notebooka)."""
    logp = ROOT / log
    if logp.exists():
        logp.unlink()   # log od zera — bramka val_ce czyta tylko ten run
    cmd = [sys.executable, "train.py", "--mode", "lora", "--task", task,
           "--train", f"data/{task}_train.npz", "--val", f"data/{task}_val.npz",
           "--lora-rank", RANK, "--lora-alpha", ALPHA,
           "--epochs", epochs, "--context", CTX,
           "--micro-batch", micro_batch, "--grad-accum", 1, "--seed", SEED,
           "--out", out, "--log", log]
    if init_adapter:
        cmd += ["--init-adapter", init_adapter]
    outp = sh(cmd)
    if ARGS.dry_run:
        return outp
    m = re.search(r"total optimizer steps: (\d+)", outp)
    gate(m is not None and int(m.group(1)) > 0,
         "total optimizer steps = 0 — pusty smoke (podnies --epochs-cpt/--epochs-sft)")
    if init_adapter:
        m = re.search(r"init_adapter: (\d+) tensorow", outp)
        gate(m is not None and int(m.group(1)) == 200,
             "init_adapter != 200 tensorow — rank niezgodny z cpt_smoke?")
    return outp


def _val_ces(log):
    ces = []
    for line in (ROOT / log).read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if "val_ce" in d:
            ces.append(d["val_ce"])
    return ces


def stage_cpt():
    """prepare + CPT SMOKE (~19 krokow) + bramka val_ce nie-NaN (komorki 2.1-2.3)"""
    banner(f"cpt: prepare + trening SMOKE (--epochs {ARGS.epochs_cpt}; pelny run: run_full.py)")
    if (ROOT / f"{OUT_CPT}/last.pt").exists() and not ARGS.force_retrain:
        print(f"{OUT_CPT}/last.pt istnieje — pomijam trening (--force-retrain by przeliczyc)")
        return
    sh([sys.executable, "prepare_data.py", "--task", "cpt", "--in", "data/cpt_train.jsonl",
        "--val-frac", "0.10", "--seed", SEED, "--out-dir", "data"])
    _train("cpt", OUT_CPT, LOG_CPT, ARGS.epochs_cpt, micro_batch=2)
    if ARGS.dry_run:
        print("dry-run: bramka val_ce pominieta")
        return
    ces = _val_ces(LOG_CPT)
    gate(ces, "log bez val_ce — trening nie doszedl do evalu (padl? traceback wyzej)")
    gate(all(c == c for c in ces), "val_ce = NaN — graf do sprawdzenia")
    print(f"CPT SMOKE OK: {len(ces)} wpisow val_ce, adapter w {OUT_CPT}/last.pt")


def _demo_prompts(n_chord, n_scale, path):
    """Prompty demo Z TRENINGU (eval seen/unseen ZAMKNIETY, nietkniete; komorki 3.2/6.1)."""
    if ARGS.dry_run:   # swiezy klon nie ma data/ — czytanie pomijamy w podgladzie komend
        return []
    pairs = [json.loads(l) for l in (ROOT / "data/sft_train.jsonl")
             .read_text(encoding="utf-8").splitlines()]
    chord = [p["prompt"] for p in pairs
             if "akord" in p["prompt"].lower() or "chwyt" in p["prompt"].lower()][:n_chord]
    scale = [p["prompt"] for p in pairs if "skal" in p["prompt"].lower()][:n_scale]
    prompts = chord + scale
    gate(len(prompts) == n_chord + n_scale,
         f"oczekiwano {n_chord}+{n_scale} prompty demo, jest {len(prompts)}")
    (ROOT / "bench").mkdir(exist_ok=True)
    (ROOT / path).write_text("\n===\n".join(prompts), encoding="utf-8")
    return prompts


def stage_bench1():
    """held-out PPL + generowanie przed/po (komorki 3.1-3.2)"""
    banner("bench1: held-out PPL + demo generowania BAZA vs CPT (3 akordy + 3 skale)")
    require(f"{OUT_CPT}/last.pt", f"brak {OUT_CPT}/last.pt — najpierw etap cpt")
    sh([sys.executable, "bench.py", "--task", "cpt", "--val", "data/cpt_val.npz",
        "--ckpt", f"{OUT_CPT}/last.pt", "--name", "chords_cpt_smoke"])
    prompts = _demo_prompts(3, 3, "bench/prompts_smoke_cpt.txt")
    print("prompty demo:", " | ".join(p.splitlines()[0] for p in prompts))
    gen = lambda out, ckpt: [sys.executable, "generate.py",
                             "--prompts", "bench/prompts_smoke_cpt.txt",
                             "--out", out, "--temp", "0", "--max-new-tokens", "220",
                             "--prompts-format", "blocks", "--rep-penalty", "1.1"] + (
                                 ["--ckpt", ckpt] if ckpt else [])
    sh(gen("bench/gen_base_smoke.txt", None), tail=6)
    sh(gen("bench/gen_cpt_smoke.txt", f"{OUT_CPT}/last.pt"), tail=6)
    print("porownanie obok-obok: notebooks/pipeline_chords_smoke.ipynb 3.3 "
          "(albo porownaj bench/gen_base_smoke.txt z bench/gen_cpt_smoke.txt)")


def stage_sft():
    """prepare + SFT SMOKE, init z cpt_smoke (komorka 5.1)"""
    banner(f"sft: prepare + trening SMOKE (--epochs {ARGS.epochs_sft}, init z cpt_smoke)")
    require(f"{OUT_CPT}/last.pt", f"brak {OUT_CPT}/last.pt — najpierw etap cpt")
    if (ROOT / f"{OUT_SFT}/last.pt").exists() and not ARGS.force_retrain:
        print(f"{OUT_SFT}/last.pt istnieje — pomijam trening (--force-retrain by przeliczyc)")
        return
    sh([sys.executable, "prepare_data.py", "--task", "sft", "--in", "data/sft_train.jsonl",
        "--val-frac", "0.15", "--seed", SEED, "--out-dir", "data"])
    _train("sft", OUT_SFT, LOG_SFT, ARGS.epochs_sft, micro_batch=4,
           init_adapter=f"{OUT_CPT}/last.pt")


def stage_demo():
    """demo SFT + mini-scoring na parach TRENINGOWYCH (komorki 6.1-6.3; sanity, nie metryka)"""
    banner("demo: generowanie z sft_smoke + mini-scoring (parser -> exact match vs generator)")
    import build_chords as bc

    require(f"{OUT_SFT}/last.pt", f"brak {OUT_SFT}/last.pt — najpierw etap sft")
    prompts = _demo_prompts(4, 4, "bench/prompts_smoke.txt")
    print("prompty demo:", " | ".join(p.splitlines()[0] for p in prompts))
    sh([sys.executable, "generate.py", "--prompts", "bench/prompts_smoke.txt",
        "--out", "bench/gen_smoke.txt", "--ckpt", f"{OUT_SFT}/last.pt",
        "--temp", "0", "--max-new-tokens", "220",
        "--prompts-format", "blocks", "--rep-penalty", "1.1"], tail=3)
    if ARGS.dry_run:
        print("dry-run: mini-scoring pominiety")
        return

    def ground_truth(prompt):
        pm = re.search(r"pozycj\w* (\d+)", prompt)
        pos = int(pm.group(1)) if pm else 1
        for sym in sorted(bc.SCALES, key=len, reverse=True):   # najdluzsza nazwa pierwsza
            if sym in prompt:
                return ("scale", bc.parse_scale(bc.render_scale(sym, pos)))
        for sym in bc.CHORDS:
            if re.search(rf"\b{re.escape(sym)}\b", prompt):
                return ("chord", bc.parse_chord(bc.render_chord(sym)))
        return (None, None)

    raw = (ROOT / "bench/gen_smoke.txt").read_text(encoding="utf-8")
    answers = [b.split("--- RESPONSE", 1)[1].strip() for b in raw.split("=== PROMPT ")[1:]]
    gate(len(answers) == len(prompts),
         f"{len(answers)} odpowiedzi vs {len(prompts)} promptow — niedokonczone generowanie?")
    results = []
    for p, a in zip(prompts, answers):
        kind, gt = ground_truth(p)
        parsed = (bc.parse_chord(bc.strip_fence(a)) if kind == "chord"
                  else bc.parse_scale(bc.strip_fence(a)))
        results.append({"prompt": p, "pred": a, "format": parsed is not None,
                        "exact": parsed is not None and parsed == gt})
    n = len(results)
    for r in results:
        tag = "OK  " if r["exact"] else ("FMT " if r["format"] else "BAD ")
        print(f"[{tag}] {r['prompt'].splitlines()[0]}")
        if not r["exact"]:
            first = (r["pred"].splitlines()[0] if r["pred"].splitlines() else "(pusto)")
            print("      >", first[:70])
    fmt_rate = sum(r["format"] for r in results) / n
    acc = sum(r["exact"] for r in results) / n
    print(f"\nformat-adherence: {fmt_rate:.2f} | trafnosc: {acc:.2f} (n={n})")
    print("Smoke = sanity ogniwa, nie metryka. Pelny wynik (seen/unseen + CI): "
          "etap eval w run_full.py (test ZAMKNIETY, uzywany RAZ).")


HANDLERS = {"setup": stage_setup, "data": stage_data, "cpt": stage_cpt,
            "bench1": stage_bench1, "sft": stage_sft, "demo": stage_demo}


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="all", help="all albo lista przecinkowa z: "
                   + ",".join(STAGES))
    ap.add_argument("--list", action="store_true", help="wypisz etapy i wyjdz")
    ap.add_argument("--dry-run", action="store_true", help="wypisz komendy bez uruchamiania")
    ap.add_argument("--force-retrain", action="store_true",
                    help="przelicz cpt/sft mimo istniejacych checkpointow")
    ap.add_argument("--epochs-cpt", type=float, default=0.04,
                    help="epoki CPT smoke (domysl ~37 krokow; pelny run w run_full.py)")
    ap.add_argument("--epochs-sft", type=float, default=0.5,
                    help="epoki SFT smoke (domysl; pelny run w run_full.py)")
    ARGS = ap.parse_args()

    if ARGS.list:
        print("Etapow (kolejnosc kanoniczna):")
        for s in STAGES:
            print(f"  {s:8s} {HANDLERS[s].__doc__ or ''}")
        return
    stages = STAGES if ARGS.stages == "all" else [s.strip() for s in ARGS.stages.split(",")]
    for s in stages:
        if s not in STAGES:
            ap.error(f"nieznany etap: {s} (dostepne: {', '.join(STAGES)})")
    stages = [s for s in STAGES if s in stages]   # kolejnosc kanoniczna
    print("run_smoke | etapy:", " -> ".join(stages), "| dry-run:", ARGS.dry_run)
    t0 = time.time()
    for s in stages:
        HANDLERS[s]()
    print(f"\nrun_smoke KONIEC | etapy: {', '.join(stages)} | czas: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
