"""
Glyphrain v1.1 - glyph codebook (reference code)

v1.1: the trend branch and the layer notch are drawn bigger, so a state
change reads at real-time speed. The geometry must match rain.html.

Maps model features and word tokens to split-and-branch glyphs.

Status:  NEW (this is the Glyphrain proposal, not existing tooling).
Needs:   numpy only. Runs on a laptop, no GPU.

Glyph geometry (extends the Cistercian numeral layout used in the Glyph project):

    One vertical stem, four quadrants around it:
        Q0 top-right   Q1 top-left
        Q2 bottom-right Q3 bottom-left
    Each quadrant has 5 stroke slots (drawn here for the top-right quadrant;
    the others are mirror images):
        s0  top bar            stem-top  -> outer-top
        s1  middle bar         stem-mid  -> outer-mid
        s2  falling diagonal   stem-top  -> outer-mid
        s3  rising diagonal    stem-mid  -> outer-top
        s4  outer upright      outer-top -> outer-mid

    20 slots total = 20 bits = 1,048,576 glyphs (the "skeleton").
    Every stroke can be split at its midpoint into two halves (40 slots,
    about 1.1 trillion glyphs). In v1.0 the split point is used for
    BRANCHES that show a feature's state, not its identity:
        strength   0..3   -> brightness and line weight (renderer)
        trend     -1,0,+1 -> branch tick at the split of the first active
                             stroke: angled up = rising, down = fading
        layer      0..3   -> notch on the stem at one of four heights

Identity assignment (why shapes mean something):
    Features are sorted into a 4-level tree of 32 branches each, by splitting
    their decoder directions along the main direction of variation. Level 1
    picks the Q0 shape, level 2 the Q1 shape, and so on. So features that are
    close in meaning share their first quadrant (like a Chinese radical), and
    a reader learns families of glyphs, not a million unrelated marks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

GLYPH_W, GLYPH_H = 100.0, 140.0
STEM_X = 50.0
STEM_TOP, STEM_BOTTOM = 10.0, 130.0
ARM = 30.0          # how far strokes reach from the stem
BAND = 30.0         # vertical size of a quadrant

# Stroke slots for the top-right quadrant, as (x0, y0, x1, y1) offsets from
# (stem x, quadrant top). dx > 0 means away from the stem; dy > 0 means away
# from the glyph's top/bottom edge toward its middle.
BASE_STROKES: List[Tuple[float, float, float, float]] = [
    (0, 0, ARM, 0),        # s0 top bar
    (0, BAND, ARM, BAND),  # s1 middle bar
    (0, 0, ARM, BAND),     # s2 falling diagonal
    (0, BAND, ARM, 0),     # s3 rising diagonal
    (ARM, 0, ARM, BAND),   # s4 outer upright
]
STROKES_PER_QUADRANT = len(BASE_STROKES)        # 5
QUADRANTS = 4
SKELETON_BITS = STROKES_PER_QUADRANT * QUADRANTS  # 20
MAX_GLYPHS = 1 << SKELETON_BITS                   # 1,048,576


def _quadrant_transform(q: int):
    """Return a function mapping base (dx, dy) to absolute (x, y) for quadrant q."""
    sx = 1 if q in (0, 2) else -1            # right quadrants go +x
    top = q in (0, 1)

    def f(dx: float, dy: float) -> Tuple[float, float]:
        x = STEM_X + sx * dx
        y = STEM_TOP + dy if top else STEM_BOTTOM - dy
        return x, y

    return f


def stroke_endpoints(q: int, s: int) -> Tuple[float, float, float, float]:
    f = _quadrant_transform(q)
    x0, y0 = f(*BASE_STROKES[s][:2])
    x1, y1 = f(*BASE_STROKES[s][2:])
    return x0, y0, x1, y1


# ---------------------------------------------------------------------------
# Glyph IDs
# ---------------------------------------------------------------------------

def glyph_bits(glyph_id: int) -> List[int]:
    """20 bits, slot order Q0 s0..s4, Q1 s0..s4, Q2..., Q3...  (bit 19 first)."""
    if not 0 <= glyph_id < MAX_GLYPHS:
        raise ValueError(f"glyph_id {glyph_id} out of range 0..{MAX_GLYPHS - 1}")
    return [(glyph_id >> (SKELETON_BITS - 1 - i)) & 1 for i in range(SKELETON_BITS)]


def glyph_id_from_path(path: Sequence[int]) -> int:
    """path = (q0, q1, q2, q3), each 0..31 (5 bits per quadrant)."""
    if len(path) != QUADRANTS or any(not 0 <= p < 32 for p in path):
        raise ValueError(f"bad path {path}")
    gid = 0
    for p in path:
        gid = (gid << STROKES_PER_QUADRANT) | p
    return gid


def path_from_glyph_id(glyph_id: int) -> Tuple[int, int, int, int]:
    return tuple((glyph_id >> (STROKES_PER_QUADRANT * (QUADRANTS - 1 - i))) & 31
                 for i in range(QUADRANTS))  # type: ignore[return-value]


@dataclass
class GlyphState:
    strength: int = 2      # 0..3
    trend: int = 0         # -1 fading, 0 steady, +1 rising
    layer_band: int = 0    # 0..3, which of the hooked layers (shallow -> deep)
    is_word: bool = False  # word glyphs get a frame so they read as output


def glyph_segments(glyph_id: int, state: Optional[GlyphState] = None) -> Dict[str, list]:
    """Line segments for one glyph, in a 100 x 140 box. Renderer-agnostic."""
    state = state or GlyphState()
    bits = glyph_bits(glyph_id)
    strokes, branches, marks = [], [], []
    strokes.append((STEM_X, STEM_TOP, STEM_X, STEM_BOTTOM))  # stem

    first_active = None
    for q in range(QUADRANTS):
        for s in range(STROKES_PER_QUADRANT):
            if bits[q * STROKES_PER_QUADRANT + s]:
                seg = stroke_endpoints(q, s)
                strokes.append(seg)
                if first_active is None:
                    first_active = seg

    # Trend branch at the split point of the first active stroke (or the stem).
    if state.trend != 0:
        x0, y0, x1, y1 = first_active or (STEM_X, STEM_TOP, STEM_X, STEM_BOTTOM)
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        branches.append((mx, my, mx + 11, my - 15 * state.trend))   # v1.1: bigger branch

    # Layer notch on the stem.
    notch_y = STEM_TOP + 15 + state.layer_band * 30
    marks.append((STEM_X - 10, notch_y, STEM_X + 10, notch_y))   # v1.1: wider notch

    return {"strokes": strokes, "branches": branches, "marks": marks}


def glyph_svg(glyph_id: int, state: Optional[GlyphState] = None,
              x: float = 0, y: float = 0, scale: float = 1.0,
              color: str = "#39ff88") -> str:
    """SVG <g> for one glyph. Brightness and weight come from state.strength."""
    state = state or GlyphState()
    seg = glyph_segments(glyph_id, state)
    opacity = [0.25, 0.5, 0.75, 1.0][max(0, min(3, state.strength))]
    width = [2.0, 3.0, 4.0, 5.0][max(0, min(3, state.strength))]
    parts = [f'<g transform="translate({x},{y}) scale({scale})" opacity="{opacity}" '
             f'stroke="{color}" stroke-linecap="round" fill="none">']
    for (x0, y0, x1, y1) in seg["strokes"]:
        parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke-width="{width}"/>')
    for (x0, y0, x1, y1) in seg["branches"]:
        parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke-width="{width * 0.6}"/>')
    for (x0, y0, x1, y1) in seg["marks"]:
        parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x1}" y2="{y1}" stroke-width="{width * 0.6}"/>')
    if state.is_word:
        parts.append(f'<rect x="4" y="2" width="92" height="136" rx="10" stroke-width="{width * 0.5}"/>')
    parts.append("</g>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Codebook: feature index -> glyph id
# ---------------------------------------------------------------------------

def _balanced_split(vectors: np.ndarray, idx: np.ndarray, k: int) -> List[np.ndarray]:
    """Split idx into k near-equal groups ordered along the main direction of
    variation (first principal component) of their vectors. Deterministic."""
    if len(idx) <= k:
        return [idx[i:i + 1] for i in range(len(idx))] + [idx[:0]] * (k - len(idx))
    sub = vectors[idx]
    sub = sub - sub.mean(axis=0, keepdims=True)
    # Power iteration for the top principal component (cheap, no SVD of the full matrix).
    rng = np.random.default_rng(0)
    v = rng.standard_normal(sub.shape[1]).astype(sub.dtype)
    for _ in range(8):
        v = sub.T @ (sub @ v)
        v /= (np.linalg.norm(v) + 1e-8)
    order = idx[np.argsort(sub @ v, kind="stable")]
    return list(np.array_split(order, k))


@dataclass
class Codebook:
    feature_to_glyph: np.ndarray            # int32 [n_features]
    meta: dict = field(default_factory=dict)

    def glyph(self, feature_index: int) -> int:
        return int(self.feature_to_glyph[feature_index])

    def save(self, path: str) -> None:
        np.savez_compressed(path, feature_to_glyph=self.feature_to_glyph,
                            meta=json.dumps(self.meta))

    @staticmethod
    def load(path: str) -> "Codebook":
        z = np.load(path, allow_pickle=False)
        return Codebook(z["feature_to_glyph"], json.loads(str(z["meta"])))


def build_codebook(decoder_directions: np.ndarray, name: str = "") -> Codebook:
    """decoder_directions: [n_features, d_model], e.g. sae.W_dec as numpy.
    Returns a codebook where related features share glyph quadrants.
    Run once per SAE offline; save the result next to the SAE."""
    n = decoder_directions.shape[0]
    if n > MAX_GLYPHS:
        raise ValueError(f"{n} features exceed the 20-bit skeleton ({MAX_GLYPHS}); "
                         "use the 40-slot split-stroke mode for identity")
    vecs = decoder_directions / (np.linalg.norm(decoder_directions, axis=1, keepdims=True) + 1e-8)
    out = np.zeros(n, dtype=np.int32)

    def recurse(idx: np.ndarray, level: int, prefix: List[int]) -> None:
        if len(idx) == 0:
            return
        if level == QUADRANTS - 1:
            groups = [idx[i:i + 1] for i in range(len(idx))]  # last level: one per code
            if len(groups) > 32:
                raise RuntimeError("leaf overflow; balanced split should prevent this")
        else:
            groups = _balanced_split(vecs, idx, 32)
        for code, g in enumerate(groups):
            if level == QUADRANTS - 1:
                if len(g):
                    out[g[0]] = glyph_id_from_path(prefix + [code])
            else:
                recurse(g, level + 1, prefix + [code])

    # With balanced 32-way splits, each leaf holds <= 32 features as long as n <= 32**4.
    recurse(np.arange(n), 0, [])
    return Codebook(out, {"name": name, "n_features": int(n), "scheme": "pca-balanced-32x4"})


def token_glyph(token_id: int) -> int:
    """Word glyphs: token ids map straight onto the skeleton (Gemma 3's ~262k
    vocabulary fits in 20 bits). Drawn with a frame (GlyphState.is_word)."""
    return token_id % MAX_GLYPHS


# ---------------------------------------------------------------------------
# Demo: write a sample sheet (python glyph_codebook.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    rng = np.random.default_rng(7)
    fake_dec = rng.standard_normal((4096, 64)).astype(np.float32)
    cb = build_codebook(fake_dec, "demo-4096")
    assert len(set(cb.feature_to_glyph.tolist())) == 4096, "glyph ids must be unique"

    cells = []
    samples = [(f, GlyphState(strength=s, trend=t, layer_band=l))
               for f, s, t, l in [(0, 3, 1, 0), (1, 3, 0, 1), (2, 2, -1, 2), (3, 1, 0, 3),
                                  (100, 3, 1, 0), (101, 2, 0, 1), (2000, 3, -1, 2), (4095, 1, 1, 3)]]
    for i, (f, st) in enumerate(samples):
        cells.append(glyph_svg(cb.glyph(f), st, x=20 + i * 110, y=20))
    cells.append(glyph_svg(token_glyph(1234), GlyphState(strength=3, is_word=True),
                           x=20 + 8 * 110, y=20, color="#e8fff1"))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{40 + 9 * 110}" height="180" '
           f'style="background:#03110a">' + "\n".join(cells) + "</svg>")
    out = sys.argv[1] if len(sys.argv) > 1 else "sample_glyphs.svg"
    with open(out, "w") as fh:
        fh.write(svg)
    print(f"wrote {out}; codebook unique ids OK; skeleton capacity {MAX_GLYPHS:,}")
