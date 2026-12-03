#!/usr/bin/env python
"""run_full.py — sterownik pelnego runu "chords & scales" na vast.ai.

Lustrzy notebook pipeline_chords_full.ipynb etap w etap (te same komendy, bramki
i czerwone linie; dokumentacja toru: VAST_RUN.md):

  setup -> benchrepo -> data -> cpt -> bench1 -> sft -> eval -> merge -> neutral -> base9 -> publish

Uzycie (z roota projektu slayer-chords-ft):
  python run_full.py --list                        # lista etapow
  python run_full.py --dry-run --stages all        # tylko wypisz komendy (nic nie uruchamia)
  python run_full.py --stages all                  # pelny run na vast (BEZ publikacji)
  python run_full.py --stages all --push           # + publikacja HF (wymaga tokenu write)
  python run_full.py --stages cpt,sft              # wybrane etapy (kolejnosc kanoniczna)
  python run_full.py --stages eval --force-eval    # NADPISZ istniejace generacje eval (UWAZAJ!)

Bramki (hard fail z komunikatem):
  - cpt/sft: "total optimizer steps: N" MUSI byc > 0; sft: "init_adapter: 200 tensorow"
  - cpt: val CE trend MUSI byc malejacy (rosnacy = odpal z --epochs-cpt mniejszym)
  - eval: zbiory sft_eval_seen/unseen ZAMKNIETE — jesli bench/gen_{seen,unseen}.txt
    juz istnieja, skrypt ODMAWIA (test palisz RAZ) chyba ze podasz --force-eval
  - publish: tylko z --push i po zalogowaniu HF (huggingface-cli login / HF_TOKEN)
  - base9: wymaga --base9-cmd (szablon z {repo} {parent} {merged}); bez niego etap
    konczy sie ostrzezeniem — brama odpalana recznie przed publikacja

Resume: etapy cpt/sft/merge pomijaja istniejace wyjscia (--force-retrain by przeliczyc).
Kazdy etap wypisuje komendy przed wykonaniem; wyjscie treningow leci tez na stdout.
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
SEED = 21450
RANK, ALPHA = 32, 32
CTX = 512
NS = "pawel-aksiutowicz"
DATASET_REPO = f"{NS}/slayer-chords-scales-ascii"
CPT_REPO = f"{NS}/Slayer1B-1.10-chords-cpt-lora"
SFT_REPO = f"{NS}/Slayer1B-1.10-chords-scales-lora"
BENCH_REPO = "slayerlabs/benchmarks-fabryka-ai"
BENCH_DIR = ROOT.parent / "benchmarks-fabryka-ai"
NEUTRAL = [
    "Deszcz padal cala noc, a rano ulice lsnialy w sloncu.",
    "W bibliotece pozyczylem trzy powiesci i zbior opowiadan.",
    "Spotkanie zaplanowano na czwartek, w sali numer dwiescie czternascie.",
    "Herbata wystygla, zanim skonczylem czytac poranne maile.",
    "Dzien zaczal sie zwykle: kawa, wiadomosci, droga do pracy.",
    "Na targu kupilem jablka, sliwki i dwie marchwi.",
]

STAGES = ["setup", "benchrepo", "data", "cpt", "bench1", "sft",
          "eval", "merge", "neutral", "base9", "publish"]

ARGS = None  # ustawiane w main()


def banner(msg):
    print(f"\n{'=' * 72}\n=== {msg}\n{'=' * 72}", flush=True)


def sh(cmd, check=True, tail=None, echo=True):
    """Uruchom komende; wypisz wyjscie (calosc albo ogon). Zwraca stdout."""
    cmd = [str(c) for c in cmd]
    if echo or ARGS.dry_run:
        print("$", " ".join(cmd), flush=True)
    if ARGS.dry_run:
        return ""
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = (r.stdout or "") + (r.stderr or "")
    if tail and out:
        lines = out.splitlines()
        shown = "\n".join(lines[-tail:])
        print(shown, flush=True)
    elif out:
        print(out, flush=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"komenda zakonczona kodem {r.returncode}: {' '.join(cmd)}")
    return r.stdout or ""


def gate(cond, msg):
    if not cond:
        raise RuntimeError(f"BRAMKA: {msg}")


# ---------------------------------------------------------------- etapy

def stage_setup():
    """checki projektu + CUDA"""
    banner("setup: checki projektu + CUDA (jak 0.1/0.2 notebooka)")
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
    print("OK: slayer-chords-ft kompletny | LoRA r{r}/a{a} | seed {s}"
          .format(r=RANK, a=ALPHA, s=SEED))
    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"torch {torch.__version__} | cuda available: {cuda}")
        if not cuda:
            print("UWAGA: brak CUDA — trening (cpt/sft) na CPU jest niepraktyczny;"
                  " to maszyne vast z GPU (patrz VAST_RUN.md)")
    except ImportError:
        print("UWAGA: torch niedostepny — zainstaluj wymagania (pip install -r requirements.txt)")


def stage_benchrepo():
    """klon repo benchmarkow Slayera (brama base9)"""
    banner(f"benchrepo: klon {BENCH_REPO} (brama base9)")
    if BENCH_DIR.exists():
        print("repo benchmarkow juz jest:", BENCH_DIR)
        return
    if ARGS.dry_run:
        print("$ git clone https://github.com/{}.git {}".format(BENCH_REPO, BENCH_DIR))
        return
    r = subprocess.run(["git", "clone", f"https://github.com/{BENCH_REPO}.git", str(BENCH_DIR)],
                       capture_output=True, text=True)
    print(r.stdout or r.stderr)
    gate(BENCH_DIR.exists(),
         f"klon {BENCH_REPO} nieudany — sprawdz dostep (prywatne repo: SSH/token na instancji)")


def stage_data():
    """build_chords: dane syntetyczne CC0 + eval ZAMKNIETY"""
    banner("data: build_chords (CPT + SFT + eval seen/unseen + rights log + sanity)")
    sh([sys.executable, "build_chords.py", "--seed", SEED])
    for f in ("cpt_train.jsonl", "sft_train.jsonl", "sft_eval_seen.jsonl",
              "sft_eval_unseen.jsonl", "rights_log.csv"):
        gate((ROOT / "data" / f).is_file(), f"build_chords nie stworzyl data/{f}")


def _train(task, out, log, epochs, init_adapter=None, micro_batch=2):
    logp = ROOT / log
    if logp.exists():
        logp.unlink()   # log od zera — bramka trendu czyta tylko ten run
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
         "total optimizer steps = 0 — pusty trening (mb/ga albo epochs; patrz notebook 2.x)")
    if init_adapter:
        m = re.search(r"init_adapter: (\d+) tensorow", outp)
        gate(m is not None and int(m.group(1)) == 200,
             "init_adapter != 200 tensorow — rank niezgodny z adapterem CPT?")
    return outp


def _val_ces(log):
    ces = []
    for line in (ROOT / log).read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if "val_ce" in d:
            ces.append(d["val_ce"])
    return ces


def stage_cpt():
    """CPT pelny (r32, 10 epok) + bramka val CE"""
    banner("cpt: prepare_data + trening PELNY (jak 2.1/2.2) + bramka val CE (2.3)")
    if (ROOT / "outputs/chords_cpt/last.pt").exists() and not ARGS.force_retrain:
        print("outputs/chords_cpt/last.pt istnieje — pomijam trening (--force-retrain by przeliczyc)")
        return
    sh([sys.executable, "prepare_data.py", "--task", "cpt", "--in", "data/cpt_train.jsonl",
        "--val-frac", "0.10", "--seed", SEED, "--out-dir", "data"])
    _train("cpt", "outputs/chords_cpt", "outputs/chords_cpt_log.jsonl", ARGS.epochs_cpt)
    if ARGS.dry_run:
        print("dry-run: bramka val CE pominieta")
        return
    ces = _val_ces("outputs/chords_cpt_log.jsonl")
    gate(ces and all(c == c for c in ces), "brak val_ce albo NaN w logu CPT")
    gate(ces[-1] <= ces[0],
         f"val CE ROsnacy ({ces[0]:.4f} -> {ces[-1]:.4f}) — odpal z --epochs-cpt mniejszym")
    print(f"OK: val CE {ces[0]:.4f} -> {ces[-1]:.4f} (malejacy) | baseline do karty: {ces[-1]:.4f}")


def _bench1_prompts():
    """Demo generowania przed/po: wylacznie tematycznie — 3 akordy + 3 skale z treningu.
    (Anty-regresje na neutralnym PL mierzy osobno bench.py na CE — nie mieszamy z demo.)"""
    import json as _json
    pairs = [_json.loads(l) for l in (ROOT / "data/sft_train.jsonl").read_text(encoding="utf-8").splitlines()]
    chord = [p["prompt"] for p in pairs
             if ("akord" in p["prompt"].lower() or "chwyt" in p["prompt"].lower())][:3]
    scale = [p["prompt"] for p in pairs if "skal" in p["prompt"].lower()][:3]
    prompts = chord + scale
    gate(len(prompts) == 6, f"oczekiwano 6 prompty demo (3+3), jest {len(prompts)}")
    (ROOT / "bench").mkdir(exist_ok=True)
    (ROOT / "bench/prompts_cpt.txt").write_text("\n===\n".join(prompts), encoding="utf-8")
    return prompts


def stage_bench1():
    """held-out PPL + neutral-PL + generowanie przed/po"""
    banner("bench1 (po CPT): held-out PPL + anty-regresja neutral-PL + generowanie przed/po (3.x)")
    _bench1_prompts()
    sh([sys.executable, "bench.py", "--task", "cpt", "--val", "data/cpt_val.npz",
        "--ckpt", "outputs/chords_cpt/last.pt", "--name", "chords_cpt"])
    # neutral-PL (anty-regresja; prog delta CE < +0.05 czytasz z tabeli bench)
    (ROOT / "data/neutral_pl.jsonl").write_text(
        "".join(json.dumps({"text": t, "lang": "pl"}, ensure_ascii=False) + "\n" for t in NEUTRAL),
        encoding="utf-8")
    sh([sys.executable, "prepare_data.py", "--task", "cpt", "--in", "data/neutral_pl.jsonl",
        "--val-frac", "0.9", "--seed", SEED, "--out-dir", "data/neutral"])
    sh([sys.executable, "bench.py", "--task", "cpt", "--val", "data/neutral/cpt_val.npz",
        "--ckpt", "outputs/chords_cpt/last.pt", "--name", "neutral_pl_cpt"])
    # generowanie przed/po
    gen = lambda out, ckpt: [sys.executable, "generate.py", "--prompts", "bench/prompts_cpt.txt",
                             "--out", out, "--temp", "0", "--max-new-tokens", "160",
                             "--prompts-format", "blocks", "--rep-penalty", "1.1"] + (
                                 ["--ckpt", ckpt] if ckpt else [])
    sh(gen("bench/gen_base.txt", None), tail=6)
    sh(gen("bench/gen_cpt.txt", "outputs/chords_cpt/last.pt"), tail=6)
    print("porownanie obok-obok: notebook 3.4 (albo cat bench/gen_base.txt bench/gen_cpt.txt)")


def stage_sft():
    """SFT pelny (init z chords_cpt, r32) + bramki init/steps"""
    banner("sft: prepare_data + trening PELNY, init z chords_cpt (5.1)")
    if (ROOT / "outputs/chords_sft/last.pt").exists() and not ARGS.force_retrain:
        print("outputs/chords_sft/last.pt istnieje — pomijam trening (--force-retrain by przeliczyc)")
        return
    sh([sys.executable, "prepare_data.py", "--task", "sft", "--in", "data/sft_train.jsonl",
        "--val-frac", "0.15", "--seed", SEED, "--out-dir", "data"])
    _train("sft", "outputs/chords_sft", "outputs/chords_sft_log.jsonl", ARGS.epochs_sft,
           init_adapter="outputs/chords_cpt/last.pt", micro_batch=4)


def _score_split(split, gen_path):
    """Grading 1:1 z 6.2/6.3 notebooka: parse -> strukturalny exact match + bootstrap CI."""
    sys.path.insert(0, str(ROOT))
    import random
    import build_chords as bc

    def ground_truth(prompt):
        pm = re.search(r"pozycj\w* (\d+)", prompt)
        pos = int(pm.group(1)) if pm else 1
        for sym in sorted(bc.SCALES, key=len, reverse=True):
            if sym in prompt:
                return ("scale", bc.parse_scale(bc.render_scale(sym, pos)))
        for sym in bc.CHORDS:
            if re.search(rf"\b{re.escape(sym)}\b", prompt):
                return ("chord", bc.parse_chord(bc.render_chord(sym)))
        return (None, None)

    prompts = [json.loads(l)["prompt"]
               for l in (ROOT / f"data/sft_eval_{split}.jsonl").read_text(encoding="utf-8").splitlines()]
    raw = gen_path.read_text(encoding="utf-8")
    answers = [b.split("--- RESPONSE", 1)[1].strip() for b in raw.split("=== PROMPT ")[1:]]
    gate(len(answers) == len(prompts), f"{split}: {len(answers)} odpowiedzi vs {len(prompts)} promptow")
    results = []
    for p, a in zip(prompts, answers):
        kind, gt = ground_truth(p)
        parsed = (bc.parse_chord(bc.strip_fence(a)) if kind == "chord"
                  else bc.parse_scale(bc.strip_fence(a)))
        results.append({"format": parsed is not None,
                        "exact": parsed is not None and parsed == gt})
    n = len(results)
    res = {"results": results,
           "format_rate": sum(r["format"] for r in results) / n,
           "exact_match": sum(r["exact"] for r in results) / n}

    def ci_diff(a, b, n_boot=10000, seed=21450):
        rng = random.Random(seed)
        xa = [r["exact"] for r in a["results"]]
        xb = [r["exact"] for r in b["results"]]
        diffs = []
        for _ in range(n_boot):
            sa = [rng.choice(xa) for _ in xa]; sb = [rng.choice(xb) for _ in xb]
            diffs.append(sum(sa) / len(sa) - sum(sb) / len(sb))
        diffs.sort()
        return diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot)]
    return res, ci_diff


def stage_eval():
    """TEST ZAMKNIETY raz: seen/unseen + CI + metryki do karty"""
    banner("eval: TEST ZAMKNIETY raz (6.1-6.4) — seen/unseen + CI + liczby do karty")
    for split in ("seen", "unseen"):
        gp = ROOT / f"bench/gen_{split}.txt"
        if gp.exists() and not ARGS.force_eval:
            raise RuntimeError(
                f"BRAMKA: {gp} juz istnieje — zamkniety test spalony RAZ. "
                "Tylko --force-eval nadpisze (rob to wylacznie przy restartcie pelnego runu).")
    for split in ("seen", "unseen"):
        prompts = [json.loads(l)["prompt"]
                   for l in (ROOT / f"data/sft_eval_{split}.jsonl").read_text(encoding="utf-8").splitlines()]
        (ROOT / f"bench/prompts_eval_{split}.txt").write_text("\n===\n".join(prompts), encoding="utf-8")
        print(split, len(prompts), "prompty ->", f"bench/prompts_eval_{split}.txt")
        sh([sys.executable, "generate.py", "--prompts", f"bench/prompts_eval_{split}.txt",
            "--out", f"bench/gen_{split}.txt", "--ckpt", "outputs/chords_sft/last.pt",
            "--temp", "0", "--max-new-tokens", "200",
            "--prompts-format", "blocks", "--rep-penalty", "1.1"], tail=3)
    seen, unseen = None, None
    lo = hi = None
    if not ARGS.dry_run:
        seen, (lo, hi) = _score_split("seen", ROOT / "bench/gen_seen.txt")
        unseen, _ = _score_split("unseen", ROOT / "bench/gen_unseen.txt")
        d = seen["exact_match"] - unseen["exact_match"]
        pl = lambda x: f"{x:.2f}".replace(".", ",")
        metrics = {"seen": {"format_rate": seen["format_rate"], "exact_match": seen["exact_match"],
                           "n": len(seen["results"])},
                  "unseen": {"format_rate": unseen["format_rate"], "exact_match": unseen["exact_match"],
                             "n": len(unseen["results"])},
                  "diff": d, "ci95": [lo, hi],
                  "card": {"seen_exact": pl(seen["exact_match"]),
                           "unseen_exact": pl(unseen["exact_match"]),
                           "diff": pl(d), "ci95": [f"{lo:+.0%}", f"{hi:+.0%}"]}}
        (ROOT / "bench/full_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"SEEN  : format {seen['format_rate']:.0%} | exact {seen['exact_match']:.0%} "
              f"(n={len(seen['results'])})")
        print(f"UNSEEN: format {unseen['format_rate']:.0%} | exact {unseen['exact_match']:.0%} "
              f"(n={len(unseen['results'])})")
        print(f"roznica seen-unseen: {d:+.0%} (95% CI: [{lo:+.0%}, {hi:+.0%}])")
        print(f"liczby do karty (PRZECINEK dziesietny): seen {pl(seen['exact_match'])} | "
              f"unseen {pl(unseen['exact_match'])} | roznica {pl(d)}")
        print("zapisane: bench/full_metrics.json")


def stage_merge():
    """merge adaptera SFT -> pelny checkpoint"""
    banner("merge: adapter SFT -> pelny checkpoint (7.1)")
    merged = ROOT / "outputs/chords_sft_merged.pt"
    if merged.exists() and not ARGS.force_retrain:
        print(merged, "istnieje — pomijam (--force-retrain by przeliczyc)")
        return
    sh([sys.executable, "merge_adapter.py", "--adapter", "outputs/chords_sft/last.pt",
        "--out", "outputs/chords_sft_merged.pt"])
    if not ARGS.dry_run:
        gate(merged.is_file(), "merge nie stworzyl outputs/chords_sft_merged.pt")


def stage_neutral():
    """anty-regresja neutral-PL na MERGED"""
    banner("neutral: anty-regresja na MERGED (7.2)")
    if not (ROOT / "data/neutral/cpt_val.npz").exists():
        sh([sys.executable, "prepare_data.py", "--task", "cpt", "--in", "data/neutral_pl.jsonl",
            "--val-frac", "0.9", "--seed", SEED, "--out-dir", "data/neutral"])
    sh([sys.executable, "bench.py", "--task", "cpt", "--val", "data/neutral/cpt_val.npz",
        "--ckpt", "outputs/chords_sft_merged.pt", "--name", "neutral_pl_merged"])
    print("KRYTERIUM: delta CE na neutralnym PL < +0.05 (czytaj z tabeli bench powyzej)")


def stage_base9():
    """brama base9 (parent vs merged, 9 benchmarkow)"""
    banner("base9: brama 9 benchmarkow benchmarks-fabryka-ai na MERGED (7.3)")
    if not BENCH_DIR.exists():
        if ARGS.dry_run:
            print(f"dry-run: {BENCH_DIR} nie istnieje — na vast utworzy go etap benchrepo")
            return
        raise RuntimeError(f"BRAMKA: brak {BENCH_DIR} — najpierw etap benchrepo")
    print("struktura repo (przejrzyj przed runem):")
    for p in sorted(BENCH_DIR.rglob("*"))[:40]:
        if p.is_file() and p.suffix in (".py", ".json", ".md"):
            print("  ", p.relative_to(BENCH_DIR))
    if not ARGS.base9_cmd:
        print("UWAGA: brak --base9-cmd — brama NIE zostala odpalona.\n"
              "Przed publish odpal suite recznie (parent vs merged), np:\n"
              f"  cd {BENCH_DIR}\n"
              "  <runner> --model SlayerLab/Slayer1B-1.10 ...          # parent\n"
              "  <runner> --model " + str(ROOT / "outputs/chords_sft_merged.pt") + " ...\n"
              "KRYTERIUM: brak regresji >2% na 9 benchmarkach bazowych.\n"
              "Alternatywnie: --base9-cmd '<runner> {parent} {merged}' (szablony podstawiane automatycznie).")
        return
    cmd = ARGS.base9_cmd.format(repo=str(BENCH_DIR), parent="SlayerLab/Slayer1B-1.10",
                                merged=str(ROOT / "outputs/chords_sft_merged.pt"))
    out = sh(cmd, check=False)
    if "regresj" in out.lower():
        print("UWAGA: wynik bramy wymaga recznego odczytu (kryterium: brak regresji >2%)")


def stage_publish():
    """publikacja HF: dataset + adaptery + akcesoria (--push)"""
    banner("publish: HF — dataset CC0 + adaptery CPT/SFT + akcesoria (8.x, tylko --push)")
    if not ARGS.push:
        print("pomijam publish — wymaga --push (i tokenu HF z uprawnieniami write)")
        return
    if ARGS.dry_run:
        print("$ (upload datasetu + adapterow + akcesoriow — pomijam w dry-run)")
        return
    from huggingface_hub import HfApi
    import slayer_common
    from slayer_common import BASES, _download_folder
    api = HfApi()
    try:
        api.whoami()
    except Exception:
        raise RuntimeError("brak zalogowania HF — huggingface-cli login albo HF_TOKEN")
    metrics = {}
    mp = ROOT / "bench/full_metrics.json"
    if mp.exists():
        metrics = json.loads(mp.read_text(encoding="utf-8"))
    if metrics.get("card"):
        acc_s = (f"seen exact {metrics['card']['seen_exact']}, "
                 f"unseen exact {metrics['card']['unseen_exact']} (CI: {metrics['card']['ci95']})")
    else:
        acc_s = "n/a (odpal etap eval najpierw)"

    api.create_repo(DATASET_REPO, repo_type="dataset", exist_ok=True)
    for f in ["cpt_train.jsonl", "sft_train.jsonl", "sft_eval_seen.jsonl",
              "sft_eval_unseen.jsonl", "rights_log.csv"]:
        api.upload_file(path_or_fileobj=str(ROOT / "data" / f), path_in_repo=f,
                        repo_id=DATASET_REPO, repo_type="dataset")
    print("dataset:", api.repo_url(DATASET_REPO))

    folder = _download_folder(BASES["1.10"])   # akcesoria natywne (SHA-verified)

    def push_adapter(ckpt_path, repo_id, card_md):
        api.create_repo(repo_id, exist_ok=True)
        api.upload_file(path_or_fileobj=str(ckpt_path), path_in_repo="adapter_last.pt", repo_id=repo_id)
        for acc in ("config.json", "tokenizer.json", "load_slayer.py", "train_gpt_ref_r23.py"):
            api.upload_file(path_or_fileobj=str(folder / acc), path_in_repo=acc, repo_id=repo_id)
        api.upload_file(path_or_fileobj=card_md.encode("utf-8"), path_in_repo="README.md", repo_id=repo_id)
        print("model:", api.repo_url(repo_id))

    cpt_card = f"""---
language: [pl]
base_model: SlayerLab/Slayer1B-1.10
tags: [lora, cpt, chords, scales, ascii]
license: apache-2.0
---
# Slayer1B-1.10 chords & scales — CPT (LoRA r32)
LoRA r32/alpha32 CPT na syntetycznym korpusie diagramow ASCII akordow i skal (CC0).
Baza: SlayerLab/Slayer1B-1.10 @step-21450 (SHA-verified). Adapter: adapter_last.pt.
"""
    push_adapter(ROOT / "outputs/chords_cpt/last.pt", CPT_REPO, cpt_card)

    sft_card = f"""---
language: [pl]
base_model: SlayerLab/Slayer1B-1.10
tags: [lora, sft, chords, scales, ascii]
license: apache-2.0
datasets: [{DATASET_REPO}]
---
# Slayer1B-1.10 chords & scales — SFT (LoRA r32)
CPT -> SFT pipeline na Slayer1B-1.10: pytania o akordy/skale -> diagramy ASCII.
Eval programowy (parser -> strukturalny exact match): {acc_s}.
Adapter: adapter_last.pt (r32/alpha32, init z adaptera CPT). Kontekst: prompt konczy sie
'\\nDiagram:\\n'. Wyniki z PRZECINKIEM dziesietnym (konwencja Fabryki).
"""
    push_adapter(ROOT / "outputs/chords_sft/last.pt", SFT_REPO, sft_card)
    api.upload_file(path_or_fileobj=str(ROOT / "data/rights_log.csv"),
                    path_in_repo="rights_log.csv", repo_id=SFT_REPO)
    print("KONIEC FULL FLOW | merged (opcjonalny): outputs/chords_sft_merged.pt")


HANDLERS = {"setup": stage_setup, "benchrepo": stage_benchrepo, "data": stage_data,
            "cpt": stage_cpt, "bench1": stage_bench1, "sft": stage_sft,
            "eval": stage_eval, "merge": stage_merge, "neutral": stage_neutral,
            "base9": stage_base9, "publish": stage_publish}


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default="all", help="all albo lista przecinkowa z: " + ",".join(STAGES))
    ap.add_argument("--list", action="store_true", help="wypisz etapy i wyjdz")
    ap.add_argument("--dry-run", action="store_true", help="wypisz komendy bez uruchamiania")
    ap.add_argument("--force-retrain", action="store_true", help="przelicz cpt/sft/merge mimo istniejacych wyjsc")
    ap.add_argument("--force-eval", action="store_true", help="nadpisz gen_seen/unseen.txt (test ZAMKNIETY — raz!)")
    ap.add_argument("--push", action="store_true", help="publikacja na HF (8.x; wymaga tokenu write)")
    ap.add_argument("--base9-cmd", default=None,
                    help='szablon komendy bramy base9, np. "<runner> {parent} {merged}"')
    ap.add_argument("--epochs-cpt", type=int, default=10)
    ap.add_argument("--epochs-sft", type=int, default=3)
    ARGS = ap.parse_args()

    if ARGS.list:
        print("Etapow (kolejnosc kanoniczna):")
        for s in STAGES:
            print(f"  {s:10s} {HANDLERS[s].__doc__ or ''}")
        return
    stages = STAGES if ARGS.stages == "all" else [s.strip() for s in ARGS.stages.split(",")]
    for s in stages:
        if s not in STAGES:
            ap.error(f"nieznany etap: {s} (dostepne: {', '.join(STAGES)})")
    stages = [s for s in STAGES if s in stages]   # kolejnosc kanoniczna
    print("slayer-chords-ft run_full | etapy:", " -> ".join(stages),
          "| dry-run:", ARGS.dry_run, "| push:", ARGS.push)
    t0 = time.time()
    for s in stages:
        HANDLERS[s]()
    print(f"\nrun_full KONIEC | etapy: {', '.join(stages)} | czas: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
