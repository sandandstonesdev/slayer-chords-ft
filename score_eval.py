#!/usr/bin/env python
"""score_eval.py — grading zamknietego testu eval (seen/unseen) + bramki.

Wejscie: generacje bench/gen_{seen,unseen}.txt (generate.py, test ZAMKNIETY —
uzyty RAZ) + prompty data/sft_eval_{seen,unseen}.jsonl. Grading 1:1 z 6.2/6.3
notebooka pipeline_chords_full.ipynb: parse_chord/parse_scale z build_chords ->
strukturalny exact match vs ground truth z generatora; bootstrap CI roznicy
seen-unseen (per-item, 10000 resampli, seed 21450 — konwencja benchmarks-fabryka-ai).

Wyjscie: wydruk + bench/full_metrics.json (liczby do karty z PRZECINKIEM
dziesietnym — konwencja Fabryki).

Bramki (hard fail):
  - format-adherence: 100% na seen i unseen
  - exact match: seen > 90%, unseen > 60%
(--skip-gates: samo liczenie, bez bramek — np. do podgladu na smoke)

Uzycie (z roota slayer-chords-ft):
  python score_eval.py                # oba splity + bramki (takze run_full.py --stages eval)
  python score_eval.py --skip-gates   # same metryki
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import build_chords as bc   # noqa: E402  (parser + slownik + render = ground truth)

GATE_FORMAT = 1.00
GATE_SEEN, GATE_UNSEEN = 0.90, 0.60


def gate(cond, msg):
    if not cond:
        print(f"BRAMKA NIE ZDALA: {msg}", file=sys.stderr)
        raise SystemExit(1)


def ground_truth(prompt):
    pm = re.search(r"pozycj\w* (\d+)", prompt)          # "w pozycji 2", "pozycja 1", ...
    pos = int(pm.group(1)) if pm else 1
    for sym in sorted(bc.SCALES, key=len, reverse=True):  # NAJDLUZSZA nazwa pierwsza
        if sym in prompt:
            return ("scale", bc.parse_scale(bc.render_scale(sym, pos)))
    for sym in bc.CHORDS:
        if re.search(rf"\b{re.escape(sym)}\b", prompt):
            return ("chord", bc.parse_chord(bc.render_chord(sym)))
    return (None, None)


def score_split(split):
    prompts_path = ROOT / f"data/sft_eval_{split}.jsonl"
    gen_path = ROOT / f"bench/gen_{split}.txt"
    gate(prompts_path.is_file(), f"brak {prompts_path} — odpal build_chords.py (etap data)")
    gate(gen_path.is_file(), f"brak {gen_path} — najpierw generowanie (test ZAMKNIETY, RAZ)")
    prompts = [json.loads(l)["prompt"]
               for l in prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    raw = gen_path.read_text(encoding="utf-8")
    answers = [b.split("--- RESPONSE", 1)[1].strip() for b in raw.split("=== PROMPT ")[1:]]
    gate(len(answers) == len(prompts),
         f"{split}: {len(answers)} odpowiedzi vs {len(prompts)} promptow — niedokonczone generowanie?")
    results = []
    for p, a in zip(prompts, answers):
        kind, gt = ground_truth(p)
        parsed = (bc.parse_chord(bc.strip_fence(a)) if kind == "chord"
                  else bc.parse_scale(bc.strip_fence(a)))
        results.append({"prompt": p.splitlines()[0], "kind": kind,
                        "format": parsed is not None,
                        "exact": parsed is not None and parsed == gt})
    n = len(results)
    return {"results": results,
            "format_rate": sum(r["format"] for r in results) / n,
            "exact_match": sum(r["exact"] for r in results) / n}


def ci_diff(res_a, res_b, n_boot=10000, seed=21450):
    """Bootstrap CI roznicy exact seen-unseen (per-item, 1:1 z 6.3 notebooka)."""
    rng = random.Random(seed)
    xa = [r["exact"] for r in res_a["results"]]
    xb = [r["exact"] for r in res_b["results"]]
    diffs = []
    for _ in range(n_boot):
        sa = [rng.choice(xa) for _ in xa]
        sb = [rng.choice(xb) for _ in xb]
        diffs.append(sum(sa) / len(sa) - sum(sb) / len(sb))
    diffs.sort()
    return diffs[int(0.025 * n_boot)], diffs[int(0.975 * n_boot)]


def main():
    ap = argparse.ArgumentParser(description="grading eval seen/unseen + bramki")
    ap.add_argument("--skip-gates", action="store_true", help="tylko metryki, bez bramek")
    ap.add_argument("--out", default="bench/full_metrics.json", help="plik metryk (json)")
    args = ap.parse_args()

    seen = score_split("seen")
    unseen = score_split("unseen")
    lo, hi = ci_diff(seen, unseen)
    d = seen["exact_match"] - unseen["exact_match"]
    pl = lambda x: f"{x:.2f}".replace(".", ",")

    print(f"SEEN  : format {seen['format_rate']:.0%} | exact {seen['exact_match']:.0%} "
          f"(n={len(seen['results'])})")
    print(f"UNSEEN: format {unseen['format_rate']:.0%} | exact {unseen['exact_match']:.0%} "
          f"(n={len(unseen['results'])})")
    print(f"roznica seen-unseen: {d:+.0%} (95% CI: [{lo:+.0%}, {hi:+.0%}])")
    print(f"liczby do karty (PRZECINEK dziesietny): seen {pl(seen['exact_match'])} | "
          f"unseen {pl(unseen['exact_match'])} | roznica {pl(d)}")

    metrics = {"seen": {"format_rate": seen["format_rate"], "exact_match": seen["exact_match"],
                        "n": len(seen["results"])},
               "unseen": {"format_rate": unseen["format_rate"], "exact_match": unseen["exact_match"],
                          "n": len(unseen["results"])},
               "diff": d, "ci95": [lo, hi],
               "card": {"seen_exact": pl(seen["exact_match"]),
                        "unseen_exact": pl(unseen["exact_match"]),
                        "diff": pl(d), "ci95": [f"{lo:+.0%}", f"{hi:+.0%}"]}}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"zapisane: {out}")

    if args.skip_gates:
        print("--skip-gates: bramki pominiete")
        return
    gate(seen["format_rate"] == GATE_FORMAT,
         f"format-adherence seen {seen['format_rate']:.0%} != 100%")
    gate(unseen["format_rate"] == GATE_FORMAT,
         f"format-adherence unseen {unseen['format_rate']:.0%} != 100%")
    gate(seen["exact_match"] > GATE_SEEN,
         f"exact seen {seen['exact_match']:.0%} <= {GATE_SEEN:.0%}")
    gate(unseen["exact_match"] > GATE_UNSEEN,
         f"exact unseen {unseen['exact_match']:.0%} <= {GATE_UNSEEN:.0%}")
    print("BRAMKI ZDALNE: format 100% | seen > 90% | unseen > 60%")


if __name__ == "__main__":
    main()
