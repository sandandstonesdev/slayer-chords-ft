# Fine-tuning „chords & scales": Slayer1B odpowiada diagramami ASCII akordów i skal

Dedykowana, samodzielna wersia projektu `slayer-chords-ft` dla case'u **akordów i skal**: Slayer1B-1.10 uczy się odpowiadać na pytania o akordy i skale **diagramami ASCII**, dokładnie w formacie z obrazków referencyjnych. 100% danych syntetycznych (generator lokalny, seed) → **CC0**; eval **programowy** (parser ASCII → strukturalny exact match), nie ocena „na oko".

## Szybki start (Windows i Linux)

```bash
git clone <repo-url> && cd slayer-chords-ft

# srodowisko (Python >= 3.10)
python -m venv .venv
source .venv/bin/activate      # Linux (bash)
# .venv\Scripts\activate       # Windows (PowerShell)

pip install -r requirements.txt

# sanity bez GPU (identycznie na obu systemach):
python tests/test_conventions.py
python build_chords.py          # -> data/*.jsonl, deterministycznie (seed 21450)

# smoke E2E (minuty; lokalnie z GPU albo na vast — 1:1 z notebookiem smoke):
python run_smoke.py --dry-run   # podglad komend, nic nie uruchamia
python run_smoke.py             # setup -> data -> cpt -> bench1 -> sft -> demo
```

Skrypty drukuja po polsku w UTF-8 rowniez na Windows (jawne `encoding="utf-8"`
w plikach i `sys.stdout.reconfigure` w generatorze) — bez `PYTHONUTF8=1`.
Trening wymaga CUDA; na Windows pip instaluje torch CPU (smoke po UTC tylko),
pelny tor na GPU vast.ai opisuje `VAST_RUN.md`.

## Format (kanon 1:1 z obrazkami)

- **Akordy**: ta sama tabela co skale — okno **zawsze 5 progów** od progu 0 (chwyt sięgający ponad okno przesuwa je; przy obecnych 12 chwytach wszystkie mieszczą się w progach 0-4), komórka 6 znaków, kolumny po `|`; struny `e,B,G,D,A,E` od góry, `0` = struna otwarta, **pusty wiersz = struna niegrana**; notacja **PL** (`h` = B, małe litery = moll):
  ```text
  C (na gryfie, progi 0-4)
  e|--0---|------|------|------|------|
  B|------|--1---|------|------|------|
  G|--0---|------|------|------|------|
  D|------|------|--2---|------|------|
  A|------|------|------|--3---|------|
  E|------|------|------|------|------|
  ```
- **Skale**: format **pozycja** — okno **zawsze 5 progów** (puste kolumny progów zostają), komórka stałej szerokości 6 znaków, pryma w nawiasie `(n)`; **pozycja 1 = okno z prymą na strunie E** (pentatonika a-moll poz. 1 = progi 5-9), dalej rosnąco z zawijaniem:
  ```text
  a-moll pentatonika (pozycja 1)
  e|-(5)--|------|------|--8---|------|
  B|--5---|------|------|--8---|------|
  G|--5---|------|--7---|------|--9---|
  D|--5---|------|-(7)--|------|------|
  A|--5---|------|--7---|------|------|
  E|-(5)--|------|------|--8---|------|
  ```
- Wszystkie diagramy w blokach ` ```text ` (`fence()`/`strip_fence()` z `build_chords.py`).

**Seen/unseen** (test generalizacji formatu, nie zapamiętywania par): unseen akordy `h`, `a7`; unseen skale `d-moll`, `a-moll bluesowa` — zero wystąpień w CPT i SFT-train (weryfikacja po MARKERACH, nie po literach). Zbiory eval są ZAMKNIĘTE, użyte raz.

## Tory

| Tor | Plik | Kiedy |
|---|---|---|
| Smoke (sanity, minuty, benche własne) — lokalnie i vast | `python run_smoke.py` | przed każdym pełnym runem |
| Full (sterownik: etapy + bramki + resume) — lokalnie z GPU i vast | `python run_full.py` | właściwy pełny run |
| Smoke (notebook, poglądowy) | `notebooks/pipeline_chords_smoke.ipynb` | czytasz, by rozumieć etapy |
| Full (notebook, poglądowy) | `notebooks/pipeline_chords_full.ipynb` | czytasz, by rozumieć etapy |
| Dokumentacja toru vast (instancja, etapy, czerwone linie) | `VAST_RUN.md` | przed wynajmem instancji |

## Struktura

```
slayer-chords-ft/
  build_chords.py       generator danych (CPT docs + pary SFT + eval + rights log + sanity)
  prepare_data.py       JSONL -> npz (WLASNY split --val-frac; ragged-safe)
  train.py              LoRA/full, CPT/SFT, npz, --init-adapter, payload z lora_rank/alpha
  bench.py              held-out CE/PPL: rodzic (scaling=0) vs adapter vs merged
  generate.py           sample() + CLI; --prompts-format blocks (prompty wielolinijkowe),
                        --rep-penalty (sampling.py), wyjscie === PROMPT / --- RESPONSE
  merge_adapter.py      adapter -> pelne wagi (mode: full)
  lora.py               natywne LoRA (A/B fp32, scaling=alpha/rank) — 1:1 z slayer-chords-ft
  slayer_common.py      loader 1.10 step-21450 (SHA-pinned) + tokenizer v6 — 1:1 z slayer-chords-ft
  sampling.py           sign-aware repetition penalty — 1:1 z slayer-chords-ft
  run_smoke.py           sterownik smoke (lokalnie/vast): kazde ogniwo w minuty,
                        NIE dotyka zbiorow zamknietych eval
  run_full.py           sterownik pelnego runu (lokalnie z GPU/vast): etapy, bramki, resume, --push
  notebooks/pipeline_chords_smoke.ipynb  smoke E2E (poglądowy): krótki CPT+SFT, benche własne, demo
  notebooks/pipeline_chords_full.ipynb   full FLOW (poglądowy): eval RAZ, merge, brama base9, HF
  score_eval.py         grading eval seen/unseen + bootstrap CI + bramki (format 100%,
                        seen >90%, unseen >60%) -> bench/full_metrics.json (liczby do karty)
  VAST_RUN.md           dokumentacja toru vast.ai (instancja, etapy, czerwone linie)
  tests/test_conventions.py   offline testy konwencji (bez GPU)
  bench/prompts_chords.txt    przykladowe prompty (bloki ===)
  data/                 (tworzy build_chords.py)
```

## Krok po kroku

```bash
# Tory: smoke -> run_smoke.py; full -> run_full.py (lokalnie z GPU albo vast; patrz VAST_RUN.md).
# Notebooki w notebooks/ czytasz, by rozumiec etapy; skrypty sa tym, co uruchamiasz.
# Komendy ponizej to rdzen silnika — 1:1 z tym, co robi run_smoke.py i run_full.py.

# 0. Env (raz): conda create -n chords-ft python=3.12 -y && conda activate chords-ft
#    pip install -r requirements.txt
python tests/test_conventions.py        # offline sanity konwencji treningu

# 1. Dane (100% syntetyczne, CC0): CPT + SFT + eval + rights log
python build_chords.py                  # -> data/*.jsonl (split robi prepare_data!)

# 2. CPT: npz (WLASNY split! JEDNO wywolanie, nie dwa)
python prepare_data.py --task cpt --in data/cpt_train.jsonl --val-frac 0.10 --seed 21450
python train.py --mode lora --task cpt \
  --train data/cpt_train.npz --val data/cpt_val.npz \
  --lora-rank 32 --lora-alpha 32 --epochs 10 --context 512 \
  --micro-batch 2 --grad-accum 1 --seed 21450 \
  --out outputs/chords_cpt --log outputs/chords_cpt_log.jsonl
#    KONTROLA: "total optimizer steps: N" MUSI byc > 0
#    PUŁAPKA: zbyt duży micro_batch*grad_accum przy ~0.69M tokenów (realny tokenizer
#    v6; szac. słowny z build_chords ~0.16M) = ~1 krok na epokę;
#    mb2/ga1 => ~603 kroków/epokę; smoke 0.04 epoki = ~24 kroki.
#    mb2/ga1 + epochs 10; val CE rosnacy = mniej epok.

# 3. Benchmark etapu 1: rodzic vs CPT (bench sam wyłącza adapter przez scaling=0)
python bench.py --task cpt --val data/cpt_val.npz \
  --ckpt outputs/chords_cpt/last.pt --name chords_cpt
#    Anty-regresja: bench.py --task cpt --val <neutralne PL npz> --ckpt ... (próg: delta CE < +0.05)

# 4. SFT: pary {"prompt", "response"}; init z adaptera CPT, TEN SAM rank (r32)
python prepare_data.py --task sft --in data/sft_train.jsonl --val-frac 0.15 --seed 21450
python train.py --mode lora --task sft \
  --train data/sft_train.npz --val data/sft_val.npz \
  --init-adapter outputs/chords_cpt/last.pt \
  --lora-rank 32 --lora-alpha 32 --epochs 3 --context 512 \
  --micro-batch 4 --grad-accum 1 --seed 21450 \
  --out outputs/chords_sft --log outputs/chords_sft_log.jsonl
#    KONTROLA: "init_adapter: 200 tensorow" (100 warstw x A,B) + krokow > 0

# 5. Generowanie: prompty wielolinijkowe => --prompts-format blocks (separator: linia ===)
python generate.py --prompts bench/prompts_chords.txt \
  --ckpt outputs/chords_sft/last.pt --out bench/gen_sft.txt \
  --temp 0 --max-new-tokens 220 --prompts-format blocks --rep-penalty 1.1
#    wyjscie: bloki "=== PROMPT n\n{prompt}\n--- RESPONSE\n{tekst}"

# 6. Eval programowy (serce case'u): parser z build_chords.py
python - <<'PY'
import json, itertools
from pathlib import Path
from build_chords import parse_chord, parse_scale, strip_fence, render_chord, render_scale, \
    CHORDS, SCALES, TRAIN_CHORDS, TRAIN_SCALES, UNSEEN_CHORDS, UNSEEN_SCALES
import re

def ground_truth(prompt):
    pm = re.search(r"pozycj\w* (\d+)", prompt)          # "pozycji 2", "pozycja 1", ...
    pos = int(pm.group(1)) if pm else 1
    for sym in sorted(SCALES, key=len, reverse=True):    # NAJDŁUŻSZA nazwa pierwsza
        if sym in prompt: return ("scale", parse_scale(render_scale(sym, pos)))
    for sym in CHORDS:
        if re.search(rf"\b{re.escape(sym)}\b", prompt): return ("chord", parse_chord(render_chord(sym)))
    return (None, None)

for split in ("seen", "unseen"):
    prompts = [json.loads(l)["prompt"] for l in open(f"data/sft_eval_{split}.jsonl", encoding="utf-8")]
    raw = Path(f"bench/gen_{split}.txt").read_text(encoding="utf-8")
    answers = [b.split("--- RESPONSE", 1)[1].strip() for b in raw.split("=== PROMPT ")[1:]]
    ok = []
    for p, a in zip(prompts, answers):
        kind, gt = ground_truth(p)
        parsed = parse_chord(strip_fence(a)) if kind == "chord" else parse_scale(strip_fence(a))
        ok.append(parsed is not None and parsed == gt)
    print(f"{split}: format+exact {sum(ok)}/{len(ok)} = {sum(ok)/len(ok):.0%}")
PY
#    (zestaw pelny z CI robi to score_eval.py — recznie albo przez etap eval w run_full.py;
#     zapisuje bench/full_metrics.json — liczby do karty z PRZECINKIEM dziesietnym,
#     bramki: format-adherence 100%, exact seen >90%, unseen >60%)

# 7. Merge (opcjonalnie; do servingu/publikacji)
python merge_adapter.py --adapter outputs/chords_sft/last.pt --out outputs/chords_sft_merged.pt
```

## Praktyki (z poprzednich case'ów — sprawdzonych)

- **Jedno wywołanie prepare_data per task**: split robi prepare_data (`--val-frac`); wywołanie go osobno na train i val nadpisuje `*_train.npz` danymi z val.
- **r32/alpha32 wszędzie** (CPT i SFT): `--init-adapter` wymaga zgodnego ranka; od tej wersji payload zapisuje `lora_rank`/`lora_alpha`, więc bench/generate/merge czytają rank z checkpointu (fallback 32 dla starszych).
- **Kontrola kroków**: `total optimizer steps` > 0 zawsze; mały korpus → małe `--micro-batch`, `--grad-accum 1`.
- **Prompty wielolinijkowe** (kończą się `\nDiagram:\n`): w generate.py używaj `--prompts-format blocks` (bloki rozdzielone linią `===`); format `lines` (1 prompt/linię) rozbija prompt na kawałki.
- **Demo generowania (bench1) wylacznie tematyczne**: 3 akordy + 3 skale Z TRENINGU; anty-regresję na neutralnym PL mierzy osobno `bench.py` na CE (jest o PPL, nie o generowanie). Viewer pokazuje KANON (oczekiwany diagram z `build_chords`) obok BAZA vs CPT.
- **Val CE na oku**: korpus syntetyczny, deterministyczny — overfitting przychodzi szybko; rosnące val CE = przerwij (checkpoint `last.pt` co `--save-every`).
- **Dekontaminacja po MARKERACH** (`Diagram chwytu h:`, `akord a7`...), nie po literach — litera `h` w prozie teoretycznej jest celowa (uczy notacji PL).
- Zbiory `sft_eval_*.jsonl` **ZAMKNIĘTE** — użyte raz, na końcu; wynik (trafność + CI) do karty modelu. `run_full.py` pilnuje tego bramką (odmawia przy istniejących `bench/gen_*.txt`).
- **Brama base9** (pełny tor): benchmarki Slayera z repo `benchmarks-fabryka-ai` — parent vs merged, regresja >2% = stop. Konwencje Fabryki: przecinki dziesiętne w kartach; LICZBY.json tylko przez skrypt (float-noise).
- Na vast.ai: tor opisuje `VAST_RUN.md` (RTX 4090 wystarczy, LoRA ~10 GB VRAM, destroy po pobraniu); runem steruje `run_full.py` (bramki: steps > 0, val CE malejący, `init_adapter: 200 tensorów`, eval RAZ, `score_eval.py`: format 100% / seen >90% / unseen >60%); cały obieg to ułamek dolara.

## Atrybucja

- **`SlayerLab/Slayer1B-1.10`** (@step-21450, SHA-pinned) — baza Apache-2.0; natywny GPT z `train_gpt_ref_r23.py`, tokenizer v6 (SHA-pinned); ładowanie przez `load_slayer.py` (z `_download_folder`, weryfikacja SHA256 przed treningiem).
- **`slayer-chords-ft`** — konwencje silnika 1:1 z projektu bazowego: LoRA natywne r32/alpha32 (`lora.py`), `prepare_data` z własnym splitem (`--val-frac`), bench rodzic-vs-adapter (trik `scaling=0`), sign-aware repetition penalty (`sampling.py`), tor vast (u nas: `VAST_RUN.md`).
- **`slayerlabs/benchmarks-fabryka-ai`** — benchmarki bazowe (brama base9, regresja >2% = stop) i konwencje kart: przecinki dziesiętne, `LICZBY.json` tylko przez skrypt.
- **Dane** — 100% syntetyczne, **CC0**: wzorce skal i składy akordów to fakty muzyczne (nie podlegają prawu autorskiemu); generator własny, deterministyczny (`build_chords.py --seed 21450`).

## Prawa

Kod tego repozytorium: **MIT** (plik `LICENSE`). Korpus 100% syntetyczny: wzorce skal, składy akordów i strojenie to **fakty muzyczne** — nie podlegają prawu autorskiemu; generator własny, deterministyczny (`--seed 21450`). Publikacja datasetu i modelu: **CC0** (jeden wiersz w `data/rights_log.csv`). Baza Slayer1B-1.10: Apache-2.0 (atrybucja w karcie modelu).

## Publikacja (HF)

```python
# dataset:    pawel-aksiutowicz/slayer-chords-scales-ascii (data/*.jsonl + rights_log; CC0)
# model CPT:  pawel-aksiutowicz/Slayer1B-1.10-chords-cpt-lora (adapter_last.pt + akcesoria)
# model SFT:  pawel-aksiutowicz/Slayer1B-1.10-chords-scales-lora
#   adapter_last.pt (= outputs/chords_sft/last.pt) + OBOWIĄZKOWE akcesoria z folderu bazy:
#   tokenizer.json, config.json, load_slayer.py, train_gpt_ref_r23.py
#   (bez nich natywny checkpoint jest bezuzyteczny); opcjonalnie merged przez merge_adapter.py
# robi to etap publish w run_full.py (--push; karta SFT z metrykami z bench/full_metrics.json)
```

Karta modelu: pipeline (build → CPT → SFT), wyniki (held-out CE rodzic/CPT/CPT+SFT, exact-match seen/unseen z CI, anty-regresja), ograniczenia (słownik 12 chwytów + 9 skal, notacja PL z `h`).
