"""Zbuduj korpus CPT i pary SFT dla case'u "akordy i skale" (diagramy ASCII).

100% danych syntetycznych (generator lokalny, seed) -> CC0 (fakty muzyczne,
praca własna). Format 1:1 z obrazkami referencyjnymi — JEDNA tabela dla akordów
i skal (okno ZAWSZE 5 progów, puste kolumny zostają, komórka 6 znaków, kolumny
po |; struny e,B,G,D,A,E od góry):
  - akordy: nagłówek "sym (na gryfie, progi lo-hi)", okno od progu 0 (chwyt
    sięgający ponad okno przesuwa je; przy obecnych 16 chwytach wszystkie
    mieszczą się w progach 0-4); 0 = struna otwarta,
    PUSTY WIERSZ = struna niegrana (dawniej "x"); notacja PL (h = B);
  - skale: format "pozycja" (nagłówek "sym (pozycja n)", pryma w nawiasie (n),
    pozycja 1 = okno z prymą na strunie E);
  - wszystkie diagramy w blokach ```text (fence/strip_fence).

Wyjscie (JSONL, KONTRAKT slayer-chords-ft: split robi prepare_data.py --val-frac!):
  data/cpt_train.jsonl        {"text", "lang"} — korpus CPT (Wszystkie dokumenty)
  data/sft_train.jsonl        {"prompt", "response"} — pary Q&A
  data/sft_eval_seen.jsonl    prompty eval na obiektach z treningu (ZAMKNIĘTE)
  data/sft_eval_unseen.jsonl  prompty eval na obiektach UNSEEN (ZAMKNIĘTE, użycie RAZ)
  data/rights_log.csv         provenance CC0

Unseen (celowo poza treningiem; test generalizacji FORMATU):
  akordy: h, a7 | skale: d-moll, a-moll bluesowa

Uzycie:
  python build_chords.py                                  # domyslne sciezki data/
  python build_chords.py --out-dir data --seed 21450 --repeat 40
"""
import argparse
import csv
import json
import random
import re
import sys
from pathlib import Path

# Windows: przy przekierowanym stdout (pipe/plik) Python uzywa kodowania
# lokalnego (cp1250/cp1252) i drukowanie ogonkow pada na UnicodeEncodeError;
# wymuszamy UTF-8. Na Linux (stdout juz UTF-8) to no-op.
for _s in (sys.stdout, sys.stderr):
    if _s and hasattr(_s, "reconfigure") and (_s.encoding or "").lower() not in ("utf-8", "utf8"):
        _s.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# 1. Struny i akordy (kolejność JAK NA OBRAZKU: e,B,G,D,A,E od góry)
# ---------------------------------------------------------------------------
STRUNY = ["e", "B", "G", "D", "A", "E"]          # od najwyższej do najniższej

# Wartość: próg (0-12), "x" = struna niegrana. Notacja PL: duże litery = dur,
# małe = moll (jak na obrazku: "a" = a-moll, "h" = B wg konwencji PL).
CHORDS = {
    "C":  ("C dur",           [ 0, 1, 0, 2, 3,"x"]),
    "a":  ("a moll",          [ 0, 1, 2, 2, 0,"x"]),
    "e":  ("e moll",          [ 0, 0, 0, 2, 2, 0]),
    "G":  ("G dur",           [ 3, 3, 0, 0, 2, 3]),
    "D":  ("D dur",           [ 2, 3, 2, 0,"x","x"]),
    "F":  ("F dur",           [ 1, 1, 2, 3, 3, 1]),
    "E":  ("E dur",           [ 0, 0, 1, 2, 2, 0]),
    "A":  ("A dur",           [ 0, 2, 2, 2, 0,"x"]),
    "d":  ("d moll",          [ 1, 3, 2, 0,"x","x"]),
    "h":  ("h dur (H = B wg konwencji PL)", [2, 4, 4, 4, 2,"x"]),
    "a7": ("a7 (septymowa)",  [ 0, 1, 0, 2, 0,"x"]),
    "E7": ("E7 (septymowa)",  [ 0, 0, 1, 2, 2, 0]),
    "C7": ("C7 (septymowa)",  [ 3, 1, 3, 2, 3,"x"]),
    "D7": ("D7 (septymowa)",  [ 2, 1, 2, 0,"x","x"]),
    "G7": ("G7 (septymowa)",  [ 1, 0, 0, 0, 2, 3]),
    "e7": ("e7 (septymowa)",  [ 0, 0, 0, 0, 2, 0]),
}


CHORD_SPAN = 4   # okno progow akordu ma CHORD_SPAN+1 progow (jak skala: zawsze 5)


def render_chord(sym: str) -> str:
    """Tabela 1:1 ze skala: okno 5 progow, komorka 6 znakow, kolumny po |.

    Okno startuje od progu 0; chwyt siegajacy ponad okno przesuwa je tak, by
    najwyzszy prog sie zmiescil (przy CHORD_SPAN=4 wszystkie chwyty mieszcza
    sie w progach 0-4). Struna niegrana ("x") = pusty wiersz (same kreski).
    """
    frets = CHORDS[sym][1]
    hi = max(f for f in frets if f != "x")
    lo = 0 if hi <= CHORD_SPAN else hi - CHORD_SPAN
    lines = [f"{sym} (na gryfie, progi {lo}-{lo + CHORD_SPAN})"]
    for s, f in zip(STRUNY, frets):
        cells = []
        for c in range(lo, lo + CHORD_SPAN + 1):
            if isinstance(f, int) and f == c:
                cells.append(f"{str(f):-^6}")   # format string jak w skalach (lab -> :-^6)
            else:
                cells.append("-" * 6)
        lines.append(f"{s}|" + "|".join(cells) + "|")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Skale: interwały w półtonach od prymy + format "pozycja"
# ---------------------------------------------------------------------------
PITCH_STRUNY = {"e": 4, "B": 11, "G": 7, "D": 2, "A": 9, "E": 4}   # klasy pustych strun

MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR_NAT = [0, 2, 3, 5, 7, 8, 10]
PENTA_MIN = [0, 3, 5, 7, 10]
BLUES = [0, 3, 5, 6, 7, 10]

SCALES = {
    "C-dur":              ("skala C-dur (jońska)",      0,  MAJOR),
    "G-dur":              ("skala G-dur",               7,  MAJOR),
    "D-dur":              ("skala D-dur",               2,  MAJOR),
    "a-moll":             ("skala a-moll (naturalna)",  9,  MINOR_NAT),
    "e-moll":             ("skala e-moll (naturalna)",  4,  MINOR_NAT),
    "d-moll":             ("skala d-moll (naturalna)",  2,  MINOR_NAT),
    "a-moll pentatonika": ("pentatonika a-moll",        9,  PENTA_MIN),
    "e-moll pentatonika": ("pentatonika e-moll",        4,  PENTA_MIN),
    "a-moll bluesowa":    ("skala bluesowa a",          9,  BLUES),
    "E-dur":              ("skala E-dur",               4,  MAJOR),
    "A-dur":              ("skala A-dur",               9,  MAJOR),
    "g-moll":             ("skala g-moll (naturalna)",   7,  MINOR_NAT),
    "e-moll bluesowa":    ("skala bluesowa e",          4,  BLUES),
}

BOX_SPAN = 4   # okno progow ma BOX_SPAN+1 progow


def scale_positions(sym: str):
    # Numeracja ZACZYNA SIE od okna z prymą na strunie E (jak na obrazku:
    # pentatonika a-moll poz.1 = progi 5-8), dalej rosnąco z zawijaniem.
    _, root_pc, ivs = SCALES[sym]
    pcs = {(root_pc + i) % 12 for i in ivs}
    starts = [f for f in range(0, 10) if (PITCH_STRUNY["E"] + f) % 12 in pcs]
    anchor = next((f for f in starts if (PITCH_STRUNY["E"] + f) % 12 == root_pc), None)
    if anchor is None:
        anchor = next((f for f in starts if (PITCH_STRUNY["A"] + f) % 12 == root_pc), None)
    if anchor is None:
        anchor = starts[0]
    k = starts.index(anchor)
    return starts[k:] + starts[:k]


def render_scale(sym: str, pos: int = 1) -> str:
    """Tabela: okno ZAWSZE 5 progow — kolumny bez dzwiekow zostaja (puste)."""
    _, root_pc, ivs = SCALES[sym]
    pcs = {(root_pc + i) % 12 for i in ivs}
    start = scale_positions(sym)[pos - 1]
    lines = [f"{sym} (pozycja {pos})"]
    for s in STRUNY:
        cells = []
        for f in range(start, start + BOX_SPAN + 1):
            pc = (PITCH_STRUNY[s] + f) % 12
            if pc not in pcs:
                cells.append("-" * 6)
            else:
                lab = f"({f})" if pc == root_pc else str(f)
                cells.append(f"{lab:-^6}")
        lines.append(f"{s}|" + "|".join(cells) + "|")
    return "\n".join(lines)


# Bloki kodu: wymuszają monospace w UI i dają czystą granicę bloku do parsowania
FENCE_OPEN, FENCE_CLOSE = "```text", "```"


def fence(s: str) -> str:
    return FENCE_OPEN + "\n" + s + "\n" + FENCE_CLOSE


def strip_fence(t: str) -> str:
    t = t.strip()
    if t.startswith(FENCE_OPEN):
        t = t[len(FENCE_OPEN):]
        t = t.split(FENCE_CLOSE)[0] if FENCE_CLOSE in t else t
    return t.strip()


# ---------------------------------------------------------------------------
# 3. Podział seen/unseen + dokumenty CPT
# ---------------------------------------------------------------------------
UNSEEN_CHORDS = ["h", "a7"]            # celowo poza treningiem (barre + septyma)
UNSEEN_SCALES = ["d-moll", "a-moll bluesowa"]

TRAIN_CHORDS = [c for c in CHORDS if c not in UNSEEN_CHORDS]
TRAIN_SCALES = [s for s in SCALES if s not in UNSEEN_SCALES]

CHORD_INTRO = {
    "C":  "Chord C dur zbudowany jest z dźwięków c, e i g. Na gitarze granany jako chwyt otwarty z basem na strunie A.",
    "a":  "Chord a moll zawiera a, c i e. Toniczny enharmoniczny brat akordu C dur, z inną prymą.",
    "e":  "Chord e moll to najniższy z otwartych chwytów moll: e, g i h.",
    "G":  "Chord G dur wykorzystuje aż cztery palce i bas na strunie E w III progu.",
    "D":  "Chord D dur to triada d, fis i a, z pustą struną D jako basem.",
    "F":  "Chord F dur wymaga barkowego I palca na I progu — pierwszy pełny barre na drodze gitarzysty.",
    "E":  "Chord E dur zawiera gis jako tercję wielką, w I progu na strunie G.",
    "A":  "Chord A dur to triada a, cis i e, ze strunami E i e jako basem prymowym.",
    "d":  "Chord d moll to triada d, f i a, o półton ciemniejsza od D dur.",
    "E7": "Chord E7 to E dur z dodaną małą septymą d — otwarta droga do bluesa.",
    "C7": "Chord C7 to C dur z małą septymą b — dominant prowadzący do F dur.",
    "D7": "Chord D7 to triada D dur z małą septymą c — dominant prowadzący do G dur.",
    "G7": "Chord G7 zawiera f jako małą septymę — droga dominantowa do C dur.",
    "e7": "Chord e7 to e moll z dodaną małą septymą d — najczęstszy akord bluesowy.",
}
SCALE_INTRO = {
    "C-dur":  "Skala C-dur (jońska) to wzór całych i półtonów bez alteracji: c d e f g a h.",
    "G-dur":  "Skala G-dur ma jeden krzyżyk: fis. To najczęściej pierwszy „gitarowy” major.",
    "D-dur":  "Skala D-dur ma dwa krzyżyki: fis i cis.",
    "a-moll": "Skala a-moll naturalna pokrywa się dźwiękowo z C-dur — jej prymą jest a.",
    "e-moll": "Skala e-moll naturalna pokrywa się z G-dur.",
    "a-moll pentatonika": "Pentatonika a-moll to pięć dźwięków a-moll bez IV i VII stopnia: najprostsza skala na solówki.",
    "e-moll pentatonika": "Pentatonika e-moll to ten sam wzór interwałów co a-moll, o tercję niżej.",
    "E-dur":              "Skala E-dur ma cztery krzyżyki: fis, cis, gis i dis.",
    "A-dur":              "Skala A-dur ma trzy krzyżyki: fis, cis i gis.",
    "g-moll":             "Skala g-moll naturalna pokrywa się dźwiękowo z B-dur (dwa krzyżyki: fis i cis).",
    "e-moll bluesowa":    "Skala bluesowa e to pentatonika e-moll z dodaną obniżoną kwintą (blue note).",
}


def chord_doc(sym: str) -> str:
    full = CHORDS[sym][0]
    return (f"Chwyt {full} na gitarze.\n{CHORD_INTRO[sym]}\n\n"
            f"Diagram chwytu {sym}:\n\n{fence(render_chord(sym))}\n\n"
            f"W zapisie tym struny czytamy od góry: e, B, G, D, A, E. Pusty wiersz oznacza strunę niegraną, 0 — strunę otwartą, cyfry — numery progów.")


def scale_doc(sym: str) -> str:
    full = SCALES[sym][0]
    parts = [f"{full[0].upper() + full[1:]} na gitarze.\n{SCALE_INTRO[sym]}\n",
             f"Skala w zapisie pozycji (okno {BOX_SPAN + 1} progów); nawiasem (n) oznaczono prymę:"]
    for p in range(1, len(scale_positions(sym)) + 1):
        parts.append(f"\nDiagram skali {sym} (pozycja {p}):\n\n{fence(render_scale(sym, p))}\n")
    parts.append("Każda linia to jedna struna; cyfra w komórce to próg dźwięku skali, (n) = pryma.")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 4. Parser ASCII -> struktura (eval programowy; round-trip w sanity)
# ---------------------------------------------------------------------------
CHORD_HDR  = re.compile(r"^(.+?) \(na gryfie, progi (\d+)-(\d+)\)$")
CHORD_LINE = re.compile(r"^([eBGDAE])\|(.+)\|$")   # wiersz tabeli: s|komorka|komorka|...|
SCALE_HDR  = re.compile(r"^(.+?) \(pozycja (\d+)\)$")
SCALE_LINE = re.compile(r"^([eBGDAE])\|(.+)\|$")   # wiersz tabeli konczy sie "|" (naglowek konczy sie ")")


def _cells(row: str, n: int):
    """Komorki tabeli (n komorek po 6 znakow, rozdzielone |) albo None."""
    cells = row.split("|")
    if len(cells) != n or any(len(c) != 6 for c in cells):
        return None
    return cells


def parse_chord(block: str):
    """Tabela akordu -> lista progow jak w CHORDS (pusty wiersz = struna niegrana)."""
    lines = [l for l in block.strip().splitlines() if l.strip()]
    if len(lines) != 7:
        return None
    hm = CHORD_HDR.match(lines[0].strip())
    if not hm or hm.group(1) not in CHORDS:
        return None
    frets = []
    for l in lines[1:]:
        m = CHORD_LINE.match(l.strip())
        if not m or STRUNY[len(frets)] != m.group(1):
            return None
        cells = _cells(m.group(2), CHORD_SPAN + 1)
        if cells is None:
            return None
        vals = []
        for c in cells:
            core = c.replace("-", "")
            if core == "":
                continue
            if not core.isdigit():
                return None
            vals.append(int(core))
        if len(vals) > 1:          # na strunie granie jest co najwyzej 1 prog/0
            return None
        frets.append(vals[0] if vals else "x")
    return frets


def parse_scale(block: str):
    """Zwraca {"name", "pos", "notes": {struna: {próg: is_root}}} albo None."""
    lines = [l for l in block.strip().splitlines() if l.strip()]
    if len(lines) != 7:
        return None
    hm = SCALE_HDR.match(lines[0].strip())
    if not hm or hm.group(1) not in SCALES:
        return None
    out = {"name": hm.group(1), "pos": int(hm.group(2)), "notes": {}}
    for idx, l in enumerate(lines[1:]):
        m = SCALE_LINE.match(l.strip())
        if not m or STRUNY[idx] != m.group(1):
            return None
        cells = _cells(m.group(2), BOX_SPAN + 1)
        if cells is None:
            return None
        notes = {}
        for c in cells:
            core = c.replace("-", "")
            if core == "":
                continue
            m2 = re.fullmatch(r"\((\d{1,2})\)|(\d{1,2})", core)
            if not m2:
                return None
            fret = int(m2.group(1) or m2.group(2))
            notes[fret] = m2.group(1) is not None   # True = pryma (nawias)
        out["notes"][m.group(1)] = notes
    return out


# ---------------------------------------------------------------------------
# 5. Pary SFT (pole "response" — kontrakt slayer-chords-ft!)
# ---------------------------------------------------------------------------
CHORD_Q = [
    "Jak zagrac akord {sym}?",
    "Pokaz diagram chwytu {sym}.",
    "Chwyt {sym} - jak wyglada na diagramie?",
    "Podaj palcowanie akordu {sym}.",
    "Narysuj w ASCII akord {sym}.",
]
SCALE_Q = [
    "Jak wyglada skala {sym} w pozycji {pos} na gryfie?",
    "Pokaz skale {sym} (pozycja {pos}) w formacie ASCII.",
    "Podaj diagram skali {sym}, pozycja {pos}.",
    "Rozpisz na strunach skale {sym} w pozycji {pos}.",
    "Narysuj w ASCII skale {sym} (pozycja {pos}).",
]
PROMPT_SUFFIX = "\nDiagram:\n"

# prompty eval: OSOBNE parafrazy, zarezerwowane wyłącznie do testu
CHORD_Q_EVAL = "Zaproponuj diagram ASCII dla akordu {sym}."
SCALE_Q_EVAL = "Zaproponuj diagram ASCII dla skali {sym} w pozycji {pos}."


def make_pair(question: str, diagram: str) -> dict:
    return {"prompt": question + PROMPT_SUFFIX, "response": fence(diagram)}


def build_sft_chords(n_per_obj=8):
    pairs = []
    for sym in TRAIN_CHORDS:
        qs = random.sample(CHORD_Q, k=min(n_per_obj, len(CHORD_Q)))
        if len(qs) < n_per_obj:
            qs = qs + random.choices(CHORD_Q, k=n_per_obj - len(qs))
        for q in qs:
            pairs.append(make_pair(q.format(sym=sym), render_chord(sym)))
    return pairs


def build_sft_scales(n_per_pos=2, max_pos=3):
    pairs = []
    for sym in TRAIN_SCALES:
        for p in range(1, min(max_pos, len(scale_positions(sym))) + 1):
            qs = random.sample(SCALE_Q, k=min(n_per_pos, len(SCALE_Q)))
            if len(qs) < n_per_pos:
                qs = qs + random.choices(SCALE_Q, k=n_per_pos - len(qs))
            for q in qs:
                pairs.append(make_pair(q.format(sym=sym, pos=p), render_scale(sym, p)))
    return pairs


# ---------------------------------------------------------------------------
# 6. Sanity checks (uruchamiane w main; błąd = błąd generatora, nie danych)
# ---------------------------------------------------------------------------
def sanity_roundtrip():
    for sym, (_, frets) in CHORDS.items():
        rendered = render_chord(sym)
        got = parse_chord(rendered)
        assert got == frets, (f"round-trip akord {sym}: parse={got!r} != slownik={frets!r}\n"
                              f"render={rendered!r}")
    for sym in SCALES:
        _, root_pc, ivs = SCALES[sym]
        pcs = {(root_pc + i) % 12 for i in ivs}
        for p in range(1, len(scale_positions(sym)) + 1):
            rendered = render_scale(sym, p)
            parsed = parse_scale(rendered)
            assert parsed is not None and parsed["pos"] == p and parsed["name"] == sym, \
                f"round-trip skala {sym} poz. {p}: parse={parsed!r}\nrender={rendered!r}"
            for s, notes in parsed["notes"].items():
                for f, is_root in notes.items():
                    assert (PITCH_STRUNY[s] + f) % 12 in pcs, f"halucynacja: {sym}/{s}/{f}"
                    assert is_root == ((PITCH_STRUNY[s] + f) % 12 == root_pc), \
                        f"zla pryma: {sym}/{s}/{f}"
    print(f"Parser OK: round-trip {len(CHORDS)} akordow i {len(SCALES)} skal (wszystkie pozycje).")


def sanity_decontamination(corpus_docs, sft_pairs):
    # MARKERY (nazwa w kontekście diagramu/pytania), nie pojedyncze litery
    # (litera "h" jako nazwa dźwięku w prozie teoretycznej jest OK i celowa)
    train_text = "\n".join(corpus_docs) + "\n" + " ".join(r["prompt"] for r in sft_pairs)
    markers = []
    for sym in UNSEEN_CHORDS:
        markers += [f"Diagram chwytu {sym}:", f"akord {sym}", f"akordu {sym}", f"chord {sym}"]
    for sym in UNSEEN_SCALES:
        markers += [f"Diagram skali {sym}", f"skala {sym}", f"skalę {sym}", f"skale {sym}"]
    for mk in markers:
        assert train_text.count(mk) == 0, f"UNSEEN marker '{mk}' w treningu!"
    train_prompt_text = " ".join(r["prompt"] for r in sft_pairs)
    lower = train_prompt_text.lower()
    for name in UNSEEN_CHORDS + UNSEEN_SCALES:
        assert (f" {name}?" not in train_prompt_text and f" {name} " not in train_prompt_text
                and f"chord {name}" not in lower and f"akord {name}" not in lower
                and f"skala {name}" not in lower and f"skalę {name}" not in lower), \
            f"unseen {name} w SFT-train!"
    print("Dekontaminacja unseen OK (markery diagramów i pytań).")


def sanity_sft(train_pairs, eval_seen, eval_unseen):
    for r in train_pairs + eval_seen + eval_unseen:
        assert r["prompt"].endswith(PROMPT_SUFFIX), r["prompt"][-20:]
        ans = strip_fence(r["response"])
        assert parse_chord(ans) is not None or parse_scale(ans) is not None, \
            "nieparsowalna odpowiedź: " + r["response"][:50]
    train_prompts = set(r["prompt"] for r in train_pairs)
    assert not (train_prompts & set(r["prompt"] for r in eval_seen + eval_unseen))
    print("SFT sanity OK (template, parsowalność, brak duplikatów eval).")


# ---------------------------------------------------------------------------
# 7. Build + CLI
# ---------------------------------------------------------------------------
def build_corpus(repeat):
    docs = []
    for sym in TRAIN_CHORDS:
        docs.append(chord_doc(sym))
    for sym in TRAIN_SCALES:
        docs.append(scale_doc(sym))
    # dokumenty łączone (akord + skala o tej samej tonacji) — osadzenie formatu w prozie
    linked = [("C", "C-dur"), ("a", "a-moll"), ("e", "e-moll"), ("G", "G-dur"),
              ("D", "D-dur"), ("A", "a-moll pentatonika"), ("e", "e-moll pentatonika"),
              ("E", "E-dur"), ("A", "A-dur"), ("G7", "C-dur"), ("e7", "e-moll bluesowa")]
    for ch, sc in linked:
        docs.append(chord_doc(ch) + "\n\n" + scale_doc(sc))
    random.shuffle(docs)
    docs = docs * repeat          # powtórzenia: mały słownik, dużo okazji do nauki formatu
    random.shuffle(docs)
    return docs


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")   # json.dumps, nigdy repr!


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--seed", type=int, default=21450, help="seed modelu bazowego — powtarzalność")
    ap.add_argument("--repeat", type=int, default=40, help="powielenie dokumentów CPT")
    ap.add_argument("--skip-rights", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed)
    out = Path(args.out_dir)

    # --- sanity generatora ZADRZEJ nim cokolwiek zapiszemy ---
    assert set(TRAIN_CHORDS) & set(UNSEEN_CHORDS) == set()
    assert set(TRAIN_SCALES) & set(UNSEEN_SCALES) == set()
    sanity_roundtrip()

    # --- CPT korpus (JEDEN plik; split robi prepare_data.py --val-frac) ---
    docs = build_corpus(args.repeat)
    sanity_decontamination(docs, build_sft_chords() + build_sft_scales())
    write_jsonl(out / "cpt_train.jsonl", [{"text": d, "lang": "pl"} for d in docs])
    n_tok_approx = sum(len(d.split()) for d in docs) * 1.4   # PL ~1.4 tok/słowo (tokenizer v6)
    print(f"CPT: {len(docs)} dokumentów, ~{n_tok_approx/1e6:.2f}M tokenów (szac.) -> {out/'cpt_train.jsonl'}")

    # --- pary SFT + zbiory eval (ZAMKNIĘTE; użycie RAZ w etapie testu) ---
    train_pairs = build_sft_chords() + build_sft_scales()
    random.shuffle(train_pairs)
    eval_seen = ([make_pair(CHORD_Q_EVAL.format(sym=s), render_chord(s)) for s in TRAIN_CHORDS]
                 + [make_pair(SCALE_Q_EVAL.format(sym=s, pos=p), render_scale(s, p))
                    for s in TRAIN_SCALES
                    for p in range(1, min(2, len(scale_positions(s))) + 1)])
    eval_unseen = ([make_pair(CHORD_Q[i % len(CHORD_Q)].format(sym=s), render_chord(s))
                    for i, s in enumerate(UNSEEN_CHORDS)]
                   + [make_pair(SCALE_Q[i % len(SCALE_Q)].format(sym=s, pos=1), render_scale(s, 1))
                      for i, s in enumerate(UNSEEN_SCALES)])
    sanity_sft(train_pairs, eval_seen, eval_unseen)
    write_jsonl(out / "sft_train.jsonl", train_pairs)
    write_jsonl(out / "sft_eval_seen.jsonl", eval_seen)
    write_jsonl(out / "sft_eval_unseen.jsonl", eval_unseen)
    print(f"SFT: {len(train_pairs)} par train | eval seen: {len(eval_seen)} | "
          f"eval unseen: {len(eval_unseen)} -> {out}/sft_*.jsonl")

    # --- rights log (CC0; jeden wiersz: generator własny) ---
    if not args.skip_rights:
        with (out / "rights_log.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["plik", "zrodlo", "url", "licencja", "dostep", "nota"])
            w.writerow(["cpt_train.jsonl;sft_*.jsonl", "generator lokalny (build_chords.py)",
                        "-", "CC0 (fakty muzyczne, praca własna)", "2026-12-03",
                        "diagramy ASCII akordów i skal; zero komponentów zewnętrznych; "
                        f"seed {args.seed}, repeat {args.repeat}"])
        print(f"rights log -> {out/'rights_log.csv'}")


if __name__ == "__main__":
    main()
