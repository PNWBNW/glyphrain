"""
Glyphrain v1.4 - phrase books and square word glyphs (reference code)

Status:  NEW. Runs here with the Python standard library only.
         The --mine and --generate steps are the path to real books; --generate
         needs torch + transformers and a GPU and is untested in this build.

What this does
--------------
1. Reads books_src.txt (7 starter books, each a ranked list of phrases).
2. Gives every phrase a SQUARE glyph built from meaningful parts:

       +-----------+-----------+
       | Q0 book   | Q1 type   |      Q0 top-left     = which book (topic mark)
       |   mark    |   mark    |      Q1 top-right    = phrase type
       +-----------+-----------+      Q2 + Q3 (bottom) = the phrase itself,
       | Q2 phrase | Q3 phrase |                         20 bits, ranked so the
       |           |           |                         most common phrases get
       +-----------+-----------+                         the fewest strokes

   Each quadrant is a small square with 10 stroke slots (half-length strokes on
   a 3 x 3 point grid), so a square glyph has 40 slots = 40 bits. The centre
   cross is always drawn, which is what tells a word square apart from an
   upright thought glyph (a single vertical stem).

   Slots in one quadrant, in local coordinates (u away from the centre
   horizontally, v away from the centre vertically, both 0..1):
       0  outer side, near half     (1,0)   -> (1,.5)
       1  outer side, far half      (1,.5)  -> (1,1)
       2  outer edge, near half     (0,1)   -> (.5,1)
       3  outer edge, far half      (.5,1)  -> (1,1)
       4  inner upright, near half  (.5,0)  -> (.5,.5)
       5  inner upright, far half   (.5,.5) -> (.5,1)
       6  inner bar, near half      (0,.5)  -> (.5,.5)
       7  inner bar, far half       (.5,.5) -> (1,.5)
       8  long diagonal             (0,0)   -> (1,1)
       9  cross diagonal            (1,0)   -> (0,1)

   Pause marks sit outside the square: comma, full stop, question mark.
   A word with no entry in any book is SPELLED: Q0 shows an X (slots 8+9) and
   the other 30 bits carry 5 characters at 6 bits each. A longer word goes on
   in glyphs whose Q0 adds an inner upright (slots 4+8+9).

3. Encodes text against every book at once, keeping the fewest glyphs, and
   decodes glyph rows back into text. Checks each book's sample paragraph.
4. Writes books.json (frozen, versioned) for the dictionary page and the rain.

Usage
-----
    python build_books.py                      # build books.json, run checks
    python build_books.py --encode "text"      # show the glyph row for some text
    python build_books.py --mine corpus.txt --key coding --top 400
                                               # rank repeated phrases in a corpus
    python build_books.py --generate prompts.txt --out corpus.txt
                                               # collect the model's own answers
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = "1.4.0"

# ---------------------------------------------------------------------------
# Geometry and marks
# ---------------------------------------------------------------------------

SLOTS = [  # (u0, v0, u1, v1) in one quadrant
    (1, 0, 1, .5), (1, .5, 1, 1),
    (0, 1, .5, 1), (.5, 1, 1, 1),
    (.5, 0, .5, .5), (.5, .5, .5, 1),
    (0, .5, .5, .5), (.5, .5, 1, .5),
    (0, 0, 1, 1), (1, 0, 0, 1),
]
QUAD_SIGN = [(-1, -1), (1, -1), (-1, 1), (1, 1)]  # Q0 TL, Q1 TR, Q2 BL, Q3 BR

TYPES = {
    "S": ("statement", (6, 7)),
    "Q": ("question", (9,)),
    "A": ("action", (8,)),
    "L": ("link", (4, 5)),
    "T": ("thing", (0, 1, 2, 3)),
    "M": ("measure", (4, 5, 6, 7)),
    "W": ("single word", (0, 1)),
}
SPELL_MARK = (8, 9)          # first 5 letters of a spelled word
SPELL_MORE = (4, 8, 9)       # the next 5 letters of the same word
CHARSET = " abcdefghijklmnopqrstuvwxyz0123456789'-.&/@%$#+:"  # index 0 = padding
PAUSES = {",": 1, ".": 2, "?": 3}
PAUSE_CHAR = {1: ",", 2: ".", 3: "?"}


def mask_of(slots) -> int:
    m = 0
    for s in slots:
        m |= 1 << s
    return m


def _popcount(x: int) -> int:
    return bin(x).count("1")


# 20-bit phrase masks, fewest strokes first; mask 0 is skipped so every phrase
# glyph has at least one stroke in its bottom half.
RANK_MASKS = sorted(range(1, 1 << 20), key=lambda m: (_popcount(m), m))


def glyph_bits(q0: int, q1: int, low20: int) -> int:
    return q0 | (q1 << 10) | (low20 << 20)


def quads(bits: int) -> List[int]:
    return [(bits >> (10 * i)) & 0x3FF for i in range(4)]


def segments(bits: int, half: float = 40.0):
    """Line segments (x0, y0, x1, y1) centred on (0, 0), always-on cross included."""
    out = [(-half, 0, half, 0), (0, -half, 0, half)]
    for qi, qm in enumerate(quads(bits)):
        sx, sy = QUAD_SIGN[qi]
        for s, (u0, v0, u1, v1) in enumerate(SLOTS):
            if (qm >> s) & 1:
                out.append((sx * u0 * half, sy * v0 * half, sx * u1 * half, sy * v1 * half))
    return out


def svg(bits: int, pause: int = 0, size: int = 96, stroke: float = 5.0, color: str = "currentColor") -> str:
    h = size * 0.4
    pad = size / 2
    lines = "".join(
        f'<line x1="{x0 + pad:.1f}" y1="{y0 + pad:.1f}" x2="{x1 + pad:.1f}" y2="{y1 + pad:.1f}"/>'
        for x0, y0, x1, y1 in segments(bits, h)
    )
    frame = f'<rect x="{pad - h:.1f}" y="{pad - h:.1f}" width="{2 * h:.1f}" height="{2 * h:.1f}" stroke-opacity=".22" stroke-width="{stroke * .4:.1f}"/>'
    p = ""
    y = pad + h + size * 0.07
    if pause == 1:
        p = f'<line x1="{pad + h:.1f}" y1="{y - 2:.1f}" x2="{pad + h - 6:.1f}" y2="{y + 6:.1f}"/>'
    elif pause == 2:
        p = f'<rect x="{pad - 3:.1f}" y="{y - 1:.1f}" width="6" height="6" fill="{color}" stroke="none"/>'
    elif pause == 3:
        p = (f'<rect x="{pad - 3:.1f}" y="{y + 3:.1f}" width="6" height="6" fill="{color}" stroke="none"/>'
             f'<polyline points="{pad - 6:.1f},{y - 6:.1f} {pad:.1f},{y - 9:.1f} {pad + 6:.1f},{y - 6:.1f} {pad:.1f},{y:.1f}" fill="none"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size + size * .2:.0f}" '
            f'width="{size}" height="{size + size * .2:.0f}" fill="none" stroke="{color}" '
            f'stroke-width="{stroke}" stroke-linecap="square">{frame}{lines}{p}</svg>')


# ---------------------------------------------------------------------------
# Books
# ---------------------------------------------------------------------------

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’/\-][A-Za-z0-9]+)*|[.,?!;:]")


def words_of(text: str) -> List[str]:
    return [w.lower().replace("’", "'") for w in WORD_RE.findall(text) if w not in ".,?!;:"]


@dataclass
class Entry:
    book: int
    type: str
    rank: int          # rank within (book, type), 0 = most common
    phrase: str
    words: List[str]
    bits: int = 0


@dataclass
class Book:
    id: int
    key: str
    name: str
    mark: Tuple[int, ...]
    blurb: str
    entries: List[Entry] = field(default_factory=list)
    sample: str = ""


def load_source(path: str) -> List[Book]:
    books: List[Book] = []
    cur: Optional[Book] = None
    for raw in open(path, encoding="utf-8"):
        line = raw.rstrip("\n")
        if not line.strip() or line.startswith("#"):
            continue
        if line.startswith("@book"):
            head, name, mark, blurb = [p.strip() for p in line[5:].split("|")]
            bid, key = head.split()
            cur = Book(int(bid), key, name, tuple(int(s) for s in mark.split(",")), blurb)
            books.append(cur)
            continue
        assert cur is not None, "phrase before @book"
        if line.startswith("!sample|"):
            cur.sample = line.split("|", 1)[1].strip()
            continue
        t, phrase = line.split("|", 1)
        assert t in TYPES, f"unknown type {t!r}"
        rank = sum(1 for e in cur.entries if e.type == t)
        cur.entries.append(Entry(cur.id, t, rank, phrase.strip(), words_of(phrase)))
    return books


def assign_glyphs(books: List[Book]) -> None:
    marks = set()
    for b in books:
        bm = mask_of(b.mark)
        assert bm not in marks and bm not in (mask_of(SPELL_MARK), mask_of(SPELL_MORE)), f"book mark clash: {b.key}"
        marks.add(bm)
        for e in b.entries:
            e.bits = glyph_bits(bm, mask_of(TYPES[e.type][1]), RANK_MASKS[e.rank])


def check_unique(books: List[Book]) -> None:
    seen: Dict[int, Entry] = {}
    for b in books:
        dupes = Counter(" ".join(e.words) for e in b.entries)
        for p, n in dupes.items():
            assert n == 1, f"{b.key}: phrase listed twice: {p}"
        for e in b.entries:
            assert e.bits not in seen, f"glyph clash: {e.phrase} / {seen[e.bits].phrase}"
            seen[e.bits] = e


# ---------------------------------------------------------------------------
# Encode and decode
# ---------------------------------------------------------------------------

def spell_bits(word: str) -> List[int]:
    out = []
    for i in range(0, len(word), 5):
        chunk = word[i:i + 5]
        v = 0
        for k, ch in enumerate(chunk):
            idx = CHARSET.find(ch)
            if idx <= 0:
                idx = CHARSET.find("-")
            v |= idx << (6 * k)
        out.append(mask_of(SPELL_MARK if i == 0 else SPELL_MORE) | (v << 10))
    return out


def unspell(bits: int) -> str:
    v = bits >> 10
    return "".join(CHARSET[(v >> (6 * k)) & 63] for k in range(5)).rstrip(" ")


class Codec:
    def __init__(self, books: List[Book]):
        self.books = books
        self.by_bits: Dict[int, Entry] = {}
        self.index: Dict[Tuple[str, ...], List[Entry]] = {}
        self.maxlen = 1
        for b in books:
            for e in b.entries:
                self.by_bits[e.bits] = e
                self.index.setdefault(tuple(e.words), []).append(e)
                self.maxlen = max(self.maxlen, len(e.words))

    def encode(self, text: str, prefer: Optional[int] = None) -> List[Tuple[int, int]]:
        """Returns [(glyph bits, pause)], fewest glyphs, ties go to the preferred book."""
        toks = [t for t in WORD_RE.findall(text)]
        words: List[str] = []
        pause_after: Dict[int, int] = {}
        for t in toks:
            if t in ".,?!;:":
                if words:
                    pause_after[len(words) - 1] = PAUSES.get({"!": ".", ";": ",", ":": ","}.get(t, t), 2)
            else:
                words.append(t.lower().replace("’", "'"))
        n = len(words)
        INF = 10 ** 9
        best = [(INF, 0.0, None)] * (n + 1)   # (glyphs, -preference, choice)
        best[0] = (0, 0.0, None)
        for i in range(n):
            if best[i][0] >= INF:
                continue
            for j in range(i + 1, min(n, i + self.maxlen) + 1):
                # a phrase may not run across a pause
                if any(k in pause_after for k in range(i, j - 1)):
                    break
                cands = self.index.get(tuple(words[i:j]))
                if cands:
                    e = sorted(cands, key=lambda c: (c.book != prefer, c.book != 1, c.book))[0]
                    pref = (1.0 if e.book == prefer else 0.5 if e.book == 1 else 0.0) + 0.01 * (j - i)
                    cost = (best[i][0] + 1, best[i][1] - pref, ("e", e, i, j))
                    if cost[:2] < best[j][:2]:
                        best[j] = cost
                elif j == i + 1:
                    sp = spell_bits(words[i])
                    cost = (best[i][0] + len(sp), best[i][1] + 1.0, ("s", sp, i, j))
                    if cost[:2] < best[j][:2]:
                        best[j] = cost
        out: List[Tuple[int, int]] = []
        j = n
        while j > 0:
            kind, val, i, jj = best[j][2]
            pause = pause_after.get(jj - 1, 0)
            if kind == "e":
                out.append((val.bits, pause))
            else:
                glyphs = [(b, 0) for b in val]
                glyphs[-1] = (glyphs[-1][0], pause)
                out.extend(reversed(glyphs))
            j = i
        out.reverse()
        return out

    def decode(self, row: List[Tuple[int, int]]) -> str:
        parts: List[str] = []
        for bits, pause in row:
            q0 = bits & 0x3FF
            if q0 == mask_of(SPELL_MORE) and parts:
                parts[-1] += unspell(bits)
            elif q0 == mask_of(SPELL_MARK):
                parts.append(unspell(bits))
            else:
                e = self.by_bits.get(bits)
                parts.append(e.phrase if e else "(?)")
            if pause:
                parts[-1] += PAUSE_CHAR[pause]
        text = " ".join(parts)
        return re.sub(r"(^|[.?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)


def norm(text: str) -> str:
    return " ".join(w for w in WORD_RE.findall(text.lower().replace("’", "'")))


# ---------------------------------------------------------------------------
# Building real books from the model's own answers
# ---------------------------------------------------------------------------

STOP_END = set("the a an of to and or in on at for with by from as is are was be your my our their this that".split())
QWORDS = set("what how why where when who which is are can could do does did would should".split())
LINKS = set("because so if when while as for in on at after before and but which that rather instead even".split())
UNITS = set("per feet foot yards hours hour minutes day days week weeks month year percent knots miles gallons degrees".split())
VERBS = set("check run fix add make take get set send call open close read write install update review test track build "
            "keep start stop find look see go use pay sign clear guide brief file load pull pour frame order measure".split())


def guess_type(words: List[str]) -> str:
    if words[0] in QWORDS and len(words) > 2:
        return "Q"
    if any(w in UNITS for w in words) or any(w.isdigit() for w in words):
        return "M"
    if words[0] in VERBS:
        return "A"
    if words[0] in LINKS:
        return "L"
    if words[0] in ("the", "a", "an"):
        return "T"
    return "S"


def mine(corpus: str, top: int = 400, min_count: int = 3, max_len: int = 8) -> List[Tuple[str, str, int]]:
    """Rank repeated phrases (2-8 words, inside one clause) by glyphs saved."""
    counts: Counter = Counter()
    for clause in re.split(r"[.,?!;:\n]+", corpus.lower()):
        w = words_of(clause)
        for n in range(2, max_len + 1):
            for i in range(len(w) - n + 1):
                g = tuple(w[i:i + n])
                if g[-1] in STOP_END or g[0] in ("and", "or", "of"):
                    continue
                counts[g] += 1
    scored = [(c * (len(g) - 1), g, c) for g, c in counts.items() if c >= min_count]
    scored.sort(reverse=True)
    picked: List[Tuple[Tuple[str, ...], int]] = []
    for _, g, c in scored:
        # skip a phrase that is only ever seen inside a longer picked phrase
        s = " ".join(g)
        if any(s in " ".join(p) and c <= pc * 1.1 for p, pc in picked):
            continue
        picked.append((g, c))
        if len(picked) >= top:
            break
    return [(guess_type(list(g)), " ".join(g), c) for g, c in picked]


def generate(prompts_path: str, out_path: str, model: str = "google/gemma-3-4b-it", per_prompt: int = 1) -> None:
    """Collect the model's own answers to topic prompts (one prompt per line). Untested here."""
    import torch  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype="auto", device_map="auto")
    with open(out_path, "w", encoding="utf-8") as out:
        for line in open(prompts_path, encoding="utf-8"):
            p = line.strip()
            if not p:
                continue
            msgs = [{"role": "user", "content": p}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(lm.device)
            for _ in range(per_prompt):
                gen = lm.generate(ids, max_new_tokens=400, do_sample=True, temperature=0.8)
                out.write(tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip() + "\n\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build(src: str, out: str) -> Tuple[List[Book], Codec, dict]:
    books = load_source(src)
    assign_glyphs(books)
    check_unique(books)
    codec = Codec(books)
    report = {}
    for b in books:
        row = codec.encode(b.sample, prefer=b.id)
        back = codec.decode(row)
        ok = norm(back) == norm(b.sample)
        nwords = len(words_of(b.sample))
        report[b.key] = {"words": nwords, "glyphs": len(row), "round_trip": ok,
                         "spelled": sum(1 for g, _ in row if (g & 0x3FF) in (mask_of(SPELL_MARK), mask_of(SPELL_MORE)))}
        assert ok, f"{b.key}: sample did not round-trip:\n  {b.sample}\n  {back}"
    data = {
        "version": VERSION,
        "note": "Starter books: phrases hand-picked and ranked by Claude as a stand-in. "
                "Rebuild from the model's own answers with build_books.py --generate then --mine.",
        "slots": SLOTS,
        "types": {k: {"name": v[0], "mark": list(v[1])} for k, v in TYPES.items()},
        "spell_mark": list(SPELL_MARK), "spell_more": list(SPELL_MORE),
        "charset": CHARSET,
        "books": [{
            "id": b.id, "key": b.key, "name": b.name, "mark": list(b.mark), "blurb": b.blurb,
            "sample": b.sample,
            "entries": [[e.type, e.rank, e.phrase] for e in b.entries],
        } for b in books],
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"), ensure_ascii=False)
    return books, codec, report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.join(HERE, "books_src.txt"))
    ap.add_argument("--out", default=os.path.join(HERE, "books.json"))
    ap.add_argument("--encode")
    ap.add_argument("--mine")
    ap.add_argument("--key", default="mined")
    ap.add_argument("--top", type=int, default=400)
    ap.add_argument("--generate")
    a = ap.parse_args(argv)

    if a.generate:
        generate(a.generate, a.out)
        return 0
    if a.mine:
        corpus = open(a.mine, encoding="utf-8").read()
        print(f"@book 99 {a.key} | {a.key.title()} | 8,9 | Mined from {os.path.basename(a.mine)}")
        for t, p, c in mine(corpus, a.top):
            print(f"{t}|{p}")
        return 0

    books, codec, report = build(a.src, a.out)
    total = sum(len(b.entries) for b in books)
    print(f"books.json v{VERSION}: {len(books)} books, {total} entries")
    for b in books:
        r = report[b.key]
        print(f"  {b.id} {b.name:<26} {len(b.entries):>4} entries   sample: {r['words']} words -> "
              f"{r['glyphs']} glyphs ({r['spelled']} spelled), round trip {'ok' if r['round_trip'] else 'FAILED'}")
    if a.encode:
        row = codec.encode(a.encode)
        print(f"\n{len(row)} glyphs:")
        for bits, pause in row:
            e = codec.by_bits.get(bits)
            label = e.phrase if e else f"spelled '{unspell(bits)}'"
            print(f"  {bits:010x} {PAUSE_CHAR.get(pause, ' ')}  {label}")
        print("decoded:", codec.decode(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
