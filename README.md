# Fine-tuning „chords & scales": Slayer1B odpowiada diagramami ASCII akordów i skal

Slayer1B-1.10 uczy się odpowiadać na pytania o akordy i skale **diagramami ASCII**, dokładnie w formacie z obrazków referencyjnych. Dane w 100% syntetyczne (generator lokalny, seed) → **CC0**; eval **programowy** (parser ASCII → strukturalny exact match), nie ocena „na oko". Słownik: **16 chwytów i 13 skal**, notacja PL (`h` = B, małe litery = moll).

## Szybki start

```bash
git clone <repo-url> && cd slayer-chords-ft
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt                      # Python >= 3.10

python tests/test_conventions.py    # sanity offline, bez GPU
python build_chords.py              # -> data/*.jsonl, deterministycznie (seed 21450)

python run_smoke.py --dry-run       # podgląd komend, nic nie uruchamia
python run_smoke.py                 # smoke E2E (minuty; CUDA)
```

Skrypty drukują po polsku w UTF-8 także na Windows. Pełny tor (lokalnie z GPU albo na vast.ai) steruje `run_full.py`; tor vast opisuje `VAST_RUN.md`. Notebooki w `notebooks/` czytasz, by rozumieć etapy — skrypty są tym, co uruchamiasz.

## Format (kanon 1:1 z obrazkami)

**Jedna tabela** dla akordów i skal: okno **zawsze 5 progów** (puste kolumny progów zostają), komórka 6 znaków, kolumny po `|`, struny `e,B,G,D,A,E` od góry; diagramy zawsze w blokach ` ```text ` (`fence()`/`strip_fence()` z `build_chords.py`).

- **Akordy**: nagłówek `sym (na gryfie, progi lo-hi)`, okno od progu 0 (chwyt sięgający ponad okno przesuwa je; przy 16 chwytach wszystkie mieszczą się w progach 0-4); `0` = struna otwarta, **pusty wiersz = struna niegrana**:
  ```text
  C (na gryfie, progi 0-4)
  e|--0---|------|------|------|------|
  B|------|--1---|------|------|------|
  G|--0---|------|------|------|------|
  D|------|------|--2---|------|------|
  A|------|------|------|--3---|------|
  E|------|------|------|------|------|
  ```
- **Skale**: nagłówek `sym (pozycja n)`, pryma w nawiasie `(n)`; **pozycja 1 = okno z prymą na strunie E** (pentatonika a-moll poz. 1 = progi 5-9), dalej rosnąco z zawijaniem:
  ```text
  a-moll pentatonika (pozycja 1)
  e|-(5)--|------|------|--8---|------|
  B|--5---|------|------|--8---|------|
  G|--5---|------|--7---|------|--9---|
  D|--5---|------|-(7)--|------|------|
  A|--5---|------|--7---|------|------|
  E|-(5)--|------|------|--8---|------|
  ```

**Seen/unseen** (test generalizacji formatu, nie zapamiętywania par): unseen akordy `h`, `a7`; unseen skale `d-moll`, `a-moll bluesowa` — zero wystąpień w CPT i SFT-train (weryfikacja po MARKERACH, nie po literach). Zbiory eval są ZAMKNIĘTE, użyte raz.

## Komendy (rdzeń pipeline)

```bash
# 0. Sanity + dane (split robi prepare_data --val-frac, NIE build_chords!)
python tests/test_conventions.py
python build_chords.py

# 1. CPT: LoRA r32/alpha32, ctx 512, mb2/ga1 => ~949 kroków/epokę (~1,08M tokenów,
#    realny tokenizer v6; smoke 0.04 epoki = ~37 kroki). Kontrola: "total optimizer steps" > 0.
python prepare_data.py --task cpt --in data/cpt_train.jsonl --val-frac 0.10 --seed 21450
python train.py --mode lora --task cpt --train data/cpt_train.npz --val data/cpt_val.npz \
  --lora-rank 32 --lora-alpha 32 --epochs 10 --context 512 --micro-batch 2 --grad-accum 1 \
  --seed 21450 --out outputs/chords_cpt --log outputs/chords_cpt_log.jsonl

# 2. Benchmark etapu: rodzic vs CPT (bench sam wyłącza adapter przez scaling=0)
python bench.py --task cpt --val data/cpt_val.npz --ckpt outputs/chords_cpt/last.pt --name chords_cpt

# 3. SFT: init z adaptera CPT, TEN SAM rank; kontrola: "init_adapter: 200 tensorow"
python prepare_data.py --task sft --in data/sft_train.jsonl --val-frac 0.15 --seed 21450
python train.py --mode lora --task sft --train data/sft_train.npz --val data/sft_val.npz \
  --init-adapter outputs/chords_cpt/last.pt \
  --lora-rank 32 --lora-alpha 32 --epochs 3 --context 512 --micro-batch 4 --grad-accum 1 \
  --seed 21450 --out outputs/chords_sft --log outputs/chords_sft_log.jsonl

# 4. Generowanie (prompty wielolinijkowe => --prompts-format blocks; separator: linia ===)
python generate.py --prompts bench/prompts_chords.txt --ckpt outputs/chords_sft/last.pt \
  --out bench/gen_sft.txt --temp 0 --max-new-tokens 220 --prompts-format blocks --rep-penalty 1.1

# 5. Eval programowy (RAZ, na końcu): grading seen/unseen + bootstrap CI + bramki
#    (format-adherence 100%, exact seen > 90%, unseen > 60%) -> bench/full_metrics.json
python score_eval.py

# 6. Merge (opcjonalnie; do servingu/publikacji)
python merge_adapter.py --adapter outputs/chords_sft/last.pt --out outputs/chords_sft_merged.pt
```

## Pliki

| Plik | Rola |
|---|---|
| `build_chords.py` | generator danych: CPT + pary SFT + eval seen/unseen + rights log + sanity |
| `prepare_data.py` | JSONL → npz (własny split `--val-frac`; ragged-safe) |
| `train.py`, `lora.py` | LoRA/full, CPT/SFT, npz, `--init-adapter` |
| `bench.py` | held-out CE/PPL: rodzic (scaling=0) vs adapter vs merged |
| `generate.py`, `sampling.py` | sample + CLI; `--prompts-format blocks`, sign-aware rep-penalty |
| `merge_adapter.py` | adapter → pełne wagi |
| `score_eval.py` | grading eval + CI + bramki → `bench/full_metrics.json` |
| `run_smoke.py` | sterownik smoke (minuty; nie dotyka zamkniętych zbiorów eval) |
| `run_full.py` | sterownik pełnego runu: etapy, bramki, resume, `--push` |
| `notebooks/`, `tests/`, `VAST_RUN.md`, `bench/` | notebooki poglądowe; testy konwencji; tor vast; przykładowe prompty |

## Praktyki

- **Jedno wywołanie prepare_data per task** — osobne wywołanie na train i val nadpisuje `*_train.npz` danymi z val.
- **r32/alpha32 wszędzie** (CPT i SFT); `--init-adapter` wymaga zgodnego ranka.
- **Val CE na oku**: korpus syntetyczny, overfitting przychodzi szybko; rosnące val CE = przerwij (`last.pt` co `--save-every`).
- **Dekontaminacja po MARKERACH** (`Diagram chwytu h:`, `akord a7`...), nie po literach — litera `h` w prozie teoretycznej jest celowa.
- **Demo generowania wyłącznie tematyczne** (obiekty z treningu); anty-regresję na neutralnym PL mierzy `bench.py` (CE).
- **Eval RAZ**: `sft_eval_*.jsonl` zamknięte; `run_full.py` odmawia przy istniejących `bench/gen_*.txt`.
- **Brama base9** (pełny tor): benchmarki Slayera, regresja >2% = stop; liczby do karty z przecinkiem dziesiętnym.
- **vast.ai**: RTX 4090 wystarczy (LoRA ~10 GB VRAM); cały obieg to ułamek dolara.

## Prawa i publikacja

Kod repo: **MIT** (`LICENSE`). Dane 100% syntetyczne: wzorce skal i składy akordów to fakty muzyczne — nie podlegają prawu autorskiemu; generator własny, deterministyczny (`--seed 21450`). Publikacja datasetu i modelu: **CC0** (`data/rights_log.csv`). Baza Slayer1B-1.10: Apache-2.0 (atrybucja w karcie).

Publikacja HF (robi to etap publish w `run_full.py --push`): dataset `pawel-aksiutowicz/slayer-chords-scales-ascii`; adaptery `...-chords-cpt-lora` i `...-chords-scales-lora` (+ obowiązkowe akcesoria z folderu bazy: `tokenizer.json`, `config.json`, `load_slayer.py`, `train_gpt_ref_r23.py`). Karta modelu: pipeline, wyniki (held-out CE, exact-match seen/unseen z CI, anty-regresja), ograniczenia (słownik 16 chwytów + 13 skal, notacja PL z `h`).
