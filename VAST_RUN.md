# VAST_RUN — pełny run „chords & scales" na vast.ai

Ten plik opisuje **tor pełnego runu** na wynajmowanej instancji GPU (vast.ai).
Runem steruje skrypt **`run_full.py`**, który lustrzy notebook
**`notebooks/pipeline_chords_full.ipynb`** etap w etap — ten sam porządek, te same bramki
i czerwone linie. Notebook czytasz po to, by rozumieć CO każdy etap robi;
na instancji trzymasz się skryptu (resume, bramki i ochrona eval-raz są w nim).

Preflight: **`python run_smoke.py`** (minuty, ta sama instancja) — testuje każde
ogniwo na skali mini zanim odpalisz pełny run; działa też lokalnie z GPU.

```
setup -> benchrepo -> data -> cpt -> bench1 -> sft -> eval -> merge -> neutral -> base9 -> publish
```

---

## 1. Co wynająć

| Parametr | Rekomendacja | Uwagi |
|---|---|---|
| GPU | RTX 4090 (albo 3090) | Slayer1B bf16 + LoRA r32 — wystarczy 16 GB VRAM |
| Dysk | **>= 50 GB** | baza 4,1 GB (cache HF) + merged 4,3 GB + outputs + dane |
| Obraz | `pytorch/pytorch:2.x-cuda12.x` (lub równoważny z torch >= 2.4) | potem `pip install -r requirements.txt` |
| Region/cena | dowolny, interruptible ok | pełny run ≈ 30–60 min na 4090 |

## 2. Przygotowanie instancji (raz)

```bash
# a) projekt na instancję: tar/scp albo git (klonuj/transferuj katalog slayer-chords-ft)
scp -i <key> -P <port> slayer-chords-ft.tar.gz root@<host>:/root/ && ssh -i <key> -p <port> root@<host>
tar xzf slayer-chords-ft.tar.gz && cd slayer-chords-ft

# b) środowisko
pip install -r requirements.txt          # torch>=2.4, safetensors, hf_hub, tokenizers, numpy, tqdm

# c) prywatne repo benchmarków (brama base9): wymaga dostępu (SSH key albo token na instancji)
#    jeśli repo jest prywatne — skopiuj klucz/token przed `run_full.py` (etap benchrepo klonuje)

# d) publikacja HF (OPCJONALNIE, tylko gdy planujesz --push):
huggingface-cli login                    # token z uprawnieniami write, namespace pawel-aksiutowicz
```

## 3. Uruchomienie

```bash
python run_smoke.py                       # PREFLIGHT (minuty): kazde ogniwo na skali mini
python run_full.py --list                 # lista etapów
python run_full.py --dry-run --stages all # podgląd komend, nic nie uruchamia
python run_full.py --stages all           # PEŁNY RUN (bez publikacji)
python run_full.py --stages all --push    # + publikacja HF (wymaga zalogowania)
python run_full.py --stages cpt,bench1    # wybrane etapy (kolejność kanoniczna i tak zadana)
```

Flagi: `--epochs-cpt 10`, `--epochs-sft 3`, `--force-retrain` (przelicz mimo checkpointów),
`--force-eval` (patrz czerwona linia 1), `--base9-cmd '<runner> {parent} {merged}'`.

## 4. Etapy, czas (4090) i bramki

| Etap | Co robi | Czas | Bramka (fail = stop) |
|---|---|---|---|
| `setup` | checki projektu + CUDA | < 1 min | pliki silnika + payload lora_rank w train.py |
| `benchrepo` | klon `benchmarks-fabryka-ai` | ~1 min | repo istnieje (dostęp do prywatnego = SSH/token) |
| `data` | `tests/test_conventions.py` + `build_chords.py` (dane CC0 + eval zamknięty + rights log) | ~1 min | testy konwencji + sanity/dekontaminacja generatora |
| `cpt` | prepare + CPT `--epochs 10` | ~12 min | `total optimizer steps > 0`; **val CE malejący** |
| `bench1` | held-out PPL + neutral-PL + generowanie przed/po | ~5 min | kryterium delta CE < +0.05 (neutral, czytasz z tabeli) |
| `sft` | prepare + SFT `--epochs 3`, init z `chords_cpt` | ~3 min | `init_adapter: 200 tensorów` + steps > 0 |
| `eval` | **test ZAMKNIĘTY raz** + grading + CI + metryki (`score_eval.py`) | ~5 min | bramki `score_eval.py`: format 100% + seen > 90% + unseen > 60% (hard fail); `gen_*.txt` istnieją → odmowa (bez `--force-eval`) |
| `merge` | `merge_adapter.py` → `chords_sft_merged.pt` | ~5-20 min | plik merged istnieje |
| `neutral` | neutral-PL na MERGED | ~2 min | delta CE < +0.05 (czytasz z tabeli bench) |
| `base9` | suite 9 benchmarków: parent vs merged | ~5-20 min | bez `--base9-cmd`: ostrzeżenie (brama ręcznie) |
| `publish` | dataset + adaptery CPT/SFT + akcesoria na HF | ~15 min | tylko `--push` + zalogowanie HF |

Wyniki ewalu lądują w **`bench/full_metrics.json`** (format/exact seen+unseen, CI, liczby do
karty z **przecinkiem dziesiętnym** — konwencja Fabryki). Tabele CE/PPL: `bench/results.jsonl`.
Logi treningów: `outputs/chords_cpt_log.jsonl`, `outputs/chords_sft_log.jsonl`.

## 5. Czerwone linie

1. **`sft_eval_seen/unseen` palisz RAZ** — etap `eval` odmawia, gdy `bench/gen_seen.txt`
   już istnieje. `--force-eval` tylko przy restartcie przerwanego pełnego runu.
2. **Brama base9**: brak regresji >2% na 9 benchmarkach bazowych (parent vs merged).
   Bez `--base9-cmd` skrypt nie odpala suite'u — zrób to ręcznie przed `publish`.
   Konwencje Fabryki: przecinki dziesiętne w kartach; LICZBY.json tylko przez skrypt.
3. **Publikacja**: adaptery zawsze; merged opcjonalnie (4,3 GB); akcesoria natywne
   obowiązkowe (`config.json`, `tokenizer.json`, `load_slayer.py`, `train_gpt_ref_r23.py`).
4. **LoRA r32/alpha32 wszędzie**; init SFT z adaptera CPT wymaga zgodnego ranka
   (bramka `init_adapter: 200 tensorów` pilnuje).

## 6. Resume / przerwany run

- `cpt`, `sft`, `merge` pomijają istniejące wyjścia (`--force-retrain` liczy od nowa);
  przy wznowieniu po crashu: `python run_full.py --stages all` po prostu kontynuuje.
- `data` i `bench1` są deterministyczne (seed 21450) — bezpieczne do powtórki.
- Log treningu jest czyszczony przed każdym runem etapu (bramka trendu val CE czyta
  tylko bieżący przebieg).
- Zerwany w połowie eval? Generacje częściowe usuń ręcznie i przelicz cały etap z
  `--force-eval` — ale wiedz, co robisz (czerwona linia 1).

## 7. Po runie: wyniki i sprzątanie

```bash
tar czf ../chords-results.tar.gz outputs bench/full_metrics.json bench/results.jsonl \
    bench/gen_*.txt data/rights_log.csv
# scp ../chords-results.tar.gz na lokalną maszynę, potem na vast: Destroy instance
```

Checklist finałowy (bramy) — sekcja 9 notebooka full. Budżet: ułamek dolara na vast.ai
+ jeden wieczór.
