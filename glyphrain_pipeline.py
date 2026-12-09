"""
Glyphrain v1.2 - live pipeline (reference code skeleton)

v1.2: thinking and composing in one rain. Each step also streams the top 3
candidate next words, as horizontal-heavy glyphs in the same columns as the
feature threads (features use vertical-heavy glyphs), and live push and pull
links from features to those words by direct logit attribution:
    push(feature -> word) = activation x (decoder direction . unembedding row)
                            / final RMS x final-norm gain
That is a few multiplications per feature, so it keeps up at real time. It
measures the direct path only (not effects through later layers).

v1.1: real time by default (the model streams every step as fast as it runs;
the reader can slow it, pause it or step it), a column setting (16, 32, 64
or all active features) with a layer filter, and eviction of the weakest
thread when the columns are full.

One token step:
    hook activations -> SAE encode -> top-k features -> thread tracking
    -> quick links between layers -> top-3 candidate words + direct logit
    attribution links -> glyph mapping -> stream a frame
Plus: steering (tap / swipe / pin), pacing (real time / slowed / pause and step), prompt box.

Status legend used in comments:
    [PROVEN]  existing, tested tooling or a published method
    [NEW]     the Glyphrain proposal; untested, expect to tune it
    TODO      a placeholder you must fill in for your setup

Needs: Python 3.10+, a CUDA GPU (16 GB suggested for Gemma 3 4B + four 64k SAEs),
       pip install -r requirements.txt
Run:   python glyphrain_pipeline.py   then open rain.html in a browser.

This is not a finished app. Names marked TODO are places where the exact
model path, SAE release name or layer list must be checked against the
current model card and SAELens registry.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from glyph_codebook import Codebook, build_codebook, token_glyph

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------


@dataclass
class Config:
    # [PROVEN] Gemma 3 has public feature dictionaries for every size (Gemma Scope 2).
    model_name: str = "google/gemma-3-4b-it"
    # TODO: check the exact release name in the SAELens pretrained registry.
    # The model card shows "gemma-scope-2-4b-it-resid_post"; SAELens docs show
    # "gemma-scope-2-4b-it-res". Use whichever the registry lists.
    sae_release: str = "gemma-scope-2-4b-it-resid_post"
    # TODO: the subset folders cover four depths (25%, 50%, 65%, 85%).
    # Check the real layer numbers on the model card before running.
    layers: Tuple[int, ...] = (9, 17, 22, 29)
    sae_width: str = "64k"          # model card recommends 64k or 256k
    sae_l0: str = "medium"          # about 30-60 active features per token
    top_k: int = 64                 # features kept per layer per step (covers the ~30-60 active)
    width: Optional[int] = 32       # [NEW v1.1] columns shown: 16, 32 (default), 64, or None = all
    layer_filter: Optional[int] = None  # [NEW v1.1] show one layer (its number) or None = all layers
    default_pace: str = "realtime"  # [NEW v1.1] realtime | live (steps_per_sec) | tap
    on_threshold: float = 0.0       # TODO: tune per SAE (activation units)
    off_steps: int = 2              # [NEW] hysteresis: steps below threshold before a thread ends
    links_per_step: int = 24        # [NEW] strongest live links drawn per step
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    host: str = "127.0.0.1"
    port: int = 8765
    hide_text: bool = True          # the rain is the answer; text is never sent to the screen
    n_candidates: int = 3           # [NEW v1.2] candidate next words shown as forming word glyphs
    word_links_per_word: int = 8    # [NEW v1.2] strongest push/pull links kept per candidate word

    def sae_id(self, layer: int) -> str:
        # TODO: confirm the id pattern, e.g. "layer_17_width_64k_l0_medium".
        return f"layer_{layer}_width_{self.sae_width}_l0_{self.sae_l0}"


# ---------------------------------------------------------------------------
# 2. Model, SAEs, codebooks
# ---------------------------------------------------------------------------


def load_model(cfg: Config):
    """[PROVEN] Hugging Face transformers."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, torch_dtype=cfg.dtype, device_map=cfg.device)
    model.eval()
    return model, tok


def find_decoder_layers(model) -> torch.nn.ModuleList:
    """Locate the list of transformer blocks. Paths differ between model
    classes (Gemma 3 4B+ is multimodal). TODO: confirm for your model."""
    for path in ("model.layers", "model.language_model.layers",
                 "language_model.model.layers", "model.model.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("could not find decoder layers; print(model) and set the path")


def load_saes(cfg: Config) -> Dict[int, object]:
    """[PROVEN] SAELens: SAE.from_pretrained(release, sae_id, device)."""
    from sae_lens import SAE
    saes = {}
    for layer in cfg.layers:
        loaded = SAE.from_pretrained(release=cfg.sae_release, sae_id=cfg.sae_id(layer),
                                     device=cfg.device)
        # Older SAELens versions return (sae, cfg_dict, sparsity); newer return sae.
        saes[layer] = loaded[0] if isinstance(loaded, tuple) else loaded
    return saes


def load_or_build_codebooks(saes: Dict[int, object], cache_dir: str = "codebooks") -> Dict[int, Codebook]:
    """[NEW] One glyph codebook per SAE, built once from its decoder directions."""
    import os
    os.makedirs(cache_dir, exist_ok=True)
    books = {}
    for layer, sae in saes.items():
        path = os.path.join(cache_dir, f"layer_{layer}.npz")
        if os.path.exists(path):
            books[layer] = Codebook.load(path)
        else:
            w_dec = sae.W_dec.detach().float().cpu().numpy()   # [n_features, d_model]
            books[layer] = build_codebook(w_dec, name=f"layer_{layer}")
            books[layer].save(path)
    return books


def load_feature_labels(cfg: Config) -> Dict[Tuple[int, int], str]:
    """[PROVEN source, NEW use] Short plain-language labels for training mode.
    Neuronpedia hosts machine-written explanations for Gemma Scope features
    (https://docs.neuronpedia.org/api). TODO: download the explanation export
    for your SAEs once and load it here; return {(layer, feature): label}."""
    return {}


# ---------------------------------------------------------------------------
# 3. Hooks: capture activations and apply steering in the same place
# ---------------------------------------------------------------------------


@dataclass
class SteerOp:
    layer: int
    feature: int
    mode: str            # "boost" | "dampen" | "pin"
    strength: float      # boost size, in multiples of the feature's typical activation
    pin_value: float = 0.0


class HookBank:
    """[PROVEN] Forward hooks on the residual stream after each chosen block.
    Steering = add strength x decoder direction (Neuronpedia's default
    'simple additive' method). Dampen/pin = encode, edit one feature, and add
    the difference back, so the SAE's reconstruction error is left untouched."""

    def __init__(self, model, saes: Dict[int, object]):
        self.saes = saes
        self.captured: Dict[int, torch.Tensor] = {}
        self.steer: Dict[Tuple[int, int], SteerOp] = {}
        self.handles = []
        blocks = find_decoder_layers(model)
        for layer in saes:
            self.handles.append(blocks[layer].register_forward_hook(self._make_hook(layer)))

    def _make_hook(self, layer: int):
        sae = self.saes[layer]

        def hook(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output   # [batch, seq, d_model]
            ops = [op for (l, _), op in self.steer.items() if l == layer]
            if ops:
                last = hidden[:, -1:, :]
                delta = torch.zeros_like(last)
                acts = None
                for op in ops:
                    direction = sae.W_dec[op.feature].to(last.dtype)
                    if op.mode == "boost":
                        delta += op.strength * direction
                    else:
                        if acts is None:
                            acts = sae.encode(last.to(sae.W_dec.dtype))
                        current = acts[..., op.feature]
                        target = 0.0 if op.mode == "dampen" else op.pin_value
                        delta += ((target - current).unsqueeze(-1) * sae.W_dec[op.feature]).to(last.dtype)
                hidden = torch.cat([hidden[:, :-1, :], last + delta], dim=1)
            self.captured[layer] = hidden[:, -1, :].detach()
            if isinstance(output, tuple):
                return (hidden,) + tuple(output[1:])
            return hidden

        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


# ---------------------------------------------------------------------------
# 4. Features -> threads
# ---------------------------------------------------------------------------


def encode_top_k(saes, captured, cfg: Config) -> Dict[int, List[Tuple[int, float]]]:
    """[PROVEN] SAE encode, then keep the strongest k features per layer."""
    out = {}
    for layer, resid in captured.items():
        sae = saes[layer]
        acts = sae.encode(resid.to(sae.W_dec.dtype))[0]          # [n_features]
        vals, idx = torch.topk(acts, cfg.top_k)
        out[layer] = [(int(i), float(v)) for i, v in zip(idx, vals) if v > cfg.on_threshold]
    return out


@dataclass
class Thread:
    key: Tuple[int, int]           # (layer, feature)
    column: int
    born_step: int
    strengths: List[float] = field(default_factory=list)
    quiet_steps: int = 0


WORD_LAYER = -1   # [v1.2] thread key layer for candidate words


def columns_for(cfg: Config) -> int:
    """[NEW v1.1] Column count from the width setting. None = all: room for every
    feature encode_top_k keeps (top_k per shown layer)."""
    n_layers = 1 if cfg.layer_filter is not None else len(cfg.layers)
    return cfg.width if cfg.width else cfg.top_k * n_layers + cfg.n_candidates


class ThreadTracker:
    """[NEW] Keeps a feature in the same column while it stays active, so a
    column reads as one idea over time. Hysteresis stops flicker."""

    def __init__(self, cfg: Config, n_columns: int = 32, step: int = 0):
        self.cfg = cfg
        self.n_columns = n_columns
        self.threads: Dict[Tuple[int, int], Thread] = {}
        self.free_columns = list(range(n_columns))
        self.step = step

    def _evict_weakest(self, value: float) -> Optional[int]:
        """[NEW v1.1] Columns full: a stronger newcomer takes the weakest thread's column."""
        if not self.threads:
            return None
        feats = [kv for kv in self.threads.items() if kv[0][0] != WORD_LAYER]   # words are never evicted
        if not feats:
            return None
        key, weakest = min(feats, key=lambda kv: kv[1].strengths[-1] if kv[1].strengths else 0.0)
        if (weakest.strengths[-1] if weakest.strengths else 0.0) >= value:
            return None
        del self.threads[key]
        self._evicted.append(key)
        return weakest.column

    def update(self, feats: Dict[int, List[Tuple[int, float]]],
               words: Optional[List[Tuple[int, float]]] = None):
        """[v1.2] words = [(token_id, probability)] for the candidate next words.
        They take columns first (evicting the weakest feature if needed) and share
        the columns with the features, keyed (WORD_LAYER, token_id)."""
        self.step += 1
        seen = set()
        started, ended = [], []
        self._evicted = ended
        for token_id, p in (words or []):
            key = (WORD_LAYER, token_id)
            seen.add(key)
            t = self.threads.get(key)
            if t is None:
                col = self.free_columns.pop(0) if self.free_columns else self._evict_weakest(float("inf"))
                if col is None:
                    continue
                t = Thread(key, col, self.step)
                self.threads[key] = t
                started.append(key)
            t.strengths.append(p)
            t.quiet_steps = 0
        ranked = sorted(((v, l, f) for l, items in feats.items() for f, v in items), reverse=True)
        for value, layer, feature in ranked:          # strongest first, so they get columns first
            if True:
                key = (layer, feature)
                seen.add(key)
                t = self.threads.get(key)
                if t is None:
                    col = self.free_columns.pop(0) if self.free_columns else self._evict_weakest(value)
                    if col is None:
                        continue          # screen full and this feature is weaker than every shown thread
                    t = Thread(key, col, self.step)
                    self.threads[key] = t
                    started.append(key)
                t.strengths.append(value)
                t.quiet_steps = 0
        for key, t in list(self.threads.items()):
            if key not in seen:
                t.quiet_steps += 1
                t.strengths.append(0.0)
                if t.quiet_steps > (0 if key[0] == WORD_LAYER else self.cfg.off_steps):
                    ended.append(key)
                    self.free_columns.append(t.column)
                    self.free_columns.sort()
                    del self.threads[key]
        return started, ended


def trend_of(t: Thread) -> int:
    if len(t.strengths) < 2:
        return 1
    a, b = t.strengths[-2], t.strengths[-1]
    if b > a * 1.15:
        return 1
    if b < a * 0.85:
        return -1
    return 0


def strength_level(value: float, ref: float) -> int:
    """Quantize to 0..3 against a reference (e.g. the step's strongest value)."""
    if ref <= 0:
        return 0
    r = value / ref
    return 3 if r > 0.75 else 2 if r > 0.45 else 1 if r > 0.15 else 0


# ---------------------------------------------------------------------------
# 5. Links between threads
# ---------------------------------------------------------------------------


def estimate_links(saes, feats, cfg: Config) -> List[dict]:
    """[NEW, approximate] Live connectors between layers in one step.
    Score for source i (layer a) -> target j (layer b > a):
        activation_i * (decoder_direction_i . encoder_direction_j)
    This is the 'direct path' through the residual stream and ignores what
    attention and MLPs do in between, so it is a quick estimate, not a trace.
    The full trace (attribution graph) runs in replay: see deep_trace()."""
    links = []
    layers = sorted(feats)
    for a_i, la in enumerate(layers):
        for lb in layers[a_i + 1:]:
            if not feats[la] or not feats[lb]:
                continue
            src_idx = torch.tensor([f for f, _ in feats[la]], device=saes[la].W_dec.device)
            src_val = torch.tensor([v for _, v in feats[la]], device=saes[la].W_dec.device)
            dst_idx = torch.tensor([f for f, _ in feats[lb]], device=saes[lb].W_enc.device)
            dec = saes[la].W_dec[src_idx].float()                 # [s, d]
            enc = saes[lb].W_enc[:, dst_idx].float()              # [d, t]
            score = (src_val.float().unsqueeze(1) * (dec @ enc))  # [s, t]
            for s in range(score.shape[0]):
                for t in range(score.shape[1]):
                    links.append({"from": [la, int(src_idx[s])], "to": [lb, int(dst_idx[t])],
                                  "w": float(score[s, t])})
    links.sort(key=lambda e: abs(e["w"]), reverse=True)
    return links[: cfg.links_per_step]


def find_final_norm(model) -> torch.nn.Module:
    """The norm applied before the unembedding. TODO: confirm the path for your model class."""
    for path in ("model.norm", "model.language_model.norm", "language_model.model.norm", "model.model.norm"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise RuntimeError("could not find the final norm; print(model) and set the path")


class FinalRMS:
    """[PROVEN technique] Capture the RMS of the residual stream going into the final
    norm, so direct logit attribution can be scaled the way the model scales it."""

    def __init__(self, model):
        self.norm = find_final_norm(model)
        self.rms: Optional[torch.Tensor] = None
        self.handle = self.norm.register_forward_pre_hook(self._hook)

    def _hook(self, module, args):
        x = args[0][0, -1].float()
        eps = getattr(module, "eps", getattr(module, "variance_epsilon", 1e-6))
        self.rms = torch.sqrt(x.pow(2).mean() + eps)

    def gain(self) -> torch.Tensor:
        # Gemma RMSNorm multiplies by (1 + weight). TODO: other model families use weight alone.
        return 1.0 + self.norm.weight.float()


def word_candidates(logits: torch.Tensor, k: int) -> List[Tuple[int, float]]:
    """[PROVEN] Top-k next-token options with their probabilities."""
    probs = torch.softmax(logits.float(), dim=-1)
    p, idx = torch.topk(probs, k)
    return [(int(i), float(v)) for i, v in zip(idx, p)]


@torch.no_grad()
def word_links(model, saes, feats, cands, final: FinalRMS, cfg: Config) -> List[dict]:
    """[PROVEN method, NEW use] Direct logit attribution from each active feature to
    each candidate word: activation x (W_dec[f] * gain / rms) . W_U[word].
    Positive = pushes toward the word (coral), negative = pushes against (blue).
    Direct path only: effects that pass through later layers are not counted,
    so shallow features show small values even when they matter."""
    if not cands or final.rms is None:
        return []
    W_U = model.get_output_embeddings().weight                  # [vocab, d_model]
    cand_ids = torch.tensor([c for c, _ in cands], device=W_U.device)
    rows = W_U[cand_ids].float() * final.gain().to(W_U.device) / final.rms.to(W_U.device)   # [k, d]
    out = []
    for layer, items in feats.items():
        if not items:
            continue
        sae = saes[layer]
        idx = torch.tensor([f for f, _ in items], device=sae.W_dec.device)
        val = torch.tensor([v for _, v in items], device=sae.W_dec.device)
        contrib = (sae.W_dec[idx].float() @ rows.to(sae.W_dec.device).T) * val[:, None]   # [n, k]
        for j, (token_id, _) in enumerate(cands):
            col = contrib[:, j]
            top = torch.topk(col.abs(), min(cfg.word_links_per_word, len(items))).indices
            for i in top.tolist():
                out.append({"from": [layer, items[i][0]], "to": token_id, "w": round(float(col[i]), 4)})
    # keep the strongest per word across layers
    out.sort(key=lambda l: -abs(l["w"]))
    per, kept = {}, []
    for l in out:
        if per.get(l["to"], 0) < cfg.word_links_per_word:
            per[l["to"]] = per.get(l["to"], 0) + 1
            kept.append(l)
    return kept


def deep_trace(prompt_text: str, out_dir: str = "traces"):
    """[PROVEN tool] Full attribution graph for replay mode, using Anthropic's
    open-source circuit-tracer (pip install circuit-tracer). It ships
    transcoders for Gemma 3 (270M-27B, with the nnsight backend), Gemma 2 2B,
    Llama 3.2 1B, Qwen 3 and GPT-OSS 20B. Graphs take far longer than one
    step, so run this in the background and draw the result over the replayed
    rain. TODO: call the circuit-tracer CLI ('circuit-tracer attribute ...')
    or its Python API here and convert its graph JSON into Glyphrain links."""
    raise NotImplementedError


# ---------------------------------------------------------------------------
# 6. One step -> one frame
# ---------------------------------------------------------------------------


class GlyphrainSession:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.model, self.tok = load_model(cfg)
        self.saes = load_saes(cfg)
        self.books = load_or_build_codebooks(self.saes)
        self.labels = load_feature_labels(cfg)
        self.hooks = HookBank(self.model, self.saes)
        self.final = FinalRMS(self.model)                       # [v1.2] for word links
        self.tracker = ThreadTracker(cfg, n_columns=columns_for(cfg))
        self.past = None
        self.input_ids: Optional[torch.Tensor] = None
        self.layer_band = {l: i for i, l in enumerate(sorted(cfg.layers))}

    def add_prompt(self, text: str):
        """[PROVEN] Chat template + tokens. The prompt box and the first message use this."""
        msgs = [{"role": "user", "content": text}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        ids = ids.to(self.cfg.device)
        self.input_ids = ids if self.input_ids is None else torch.cat([self.input_ids, ids], dim=1)
        self.past = None   # simple v1.0 choice: re-run the whole context after a new prompt

    @torch.no_grad()
    def step(self) -> dict:
        """[PROVEN] one forward pass with a KV cache, then [NEW] the frame."""
        assert self.input_ids is not None, "add_prompt first"
        feed = self.input_ids if self.past is None else self.input_ids[:, -1:]
        out = self.model(input_ids=feed, past_key_values=self.past, use_cache=True)
        self.past = out.past_key_values
        logits = out.logits[0, -1]
        cands = word_candidates(logits, self.cfg.n_candidates)   # [v1.2] the words forming
        next_id = cands[0][0]                                   # TODO: sampling / temperature (greedy = top candidate)
        self.input_ids = torch.cat(
            [self.input_ids, torch.tensor([[next_id]], device=self.input_ids.device)], dim=1)

        feats = encode_top_k(self.saes, self.hooks.captured, self.cfg)
        if self.cfg.layer_filter is not None:               # [NEW v1.1] layer filter
            feats = {l: v for l, v in feats.items() if l == self.cfg.layer_filter}
        started, ended = self.tracker.update(feats, cands)
        links = estimate_links(self.saes, feats, self.cfg)
        wlinks = word_links(self.model, self.saes, feats, cands, self.final, self.cfg)
        return self.make_frame(feats, started, ended, links, next_id, cands, wlinks)

    def make_frame(self, feats, started, ended, links, token_id, cands=(), wlinks=()) -> dict:
        """Frame schema v1.2: v1.1 plus "candidates" and "word_links". See README.md."""
        ref = max([v for items in feats.values() for _, v in items] or [1.0])
        threads = []
        for key, t in self.tracker.threads.items():
            layer, feature = key
            if layer == WORD_LAYER:
                continue
            value = t.strengths[-1] if t.strengths else 0.0
            threads.append({
                "key": [layer, feature],
                "col": t.column,
                "glyph": self.books[layer].glyph(feature),
                "strength": strength_level(value, ref),
                "trend": trend_of(t),
                "layer_band": self.layer_band[layer],
                "label": self.labels.get(key),          # training mode only
            })
        is_end = token_id == self.tok.eos_token_id
        candidates = []
        for rank, (cid, p) in enumerate(cands):
            t = self.tracker.threads.get((WORD_LAYER, cid))
            c = {"token_id": cid, "glyph": token_glyph(cid), "col": t.column if t else None,
                 "p": round(p, 4), "strength": min(3, int(p * 4)), "chosen": cid == token_id,
                 "trend": trend_of(t) if t else 1}
            if not self.cfg.hide_text:
                c["text"] = self.tok.decode([cid])              # training mode only
            candidates.append(c)
        word = {"glyph": token_glyph(token_id), "token_id": token_id}
        if not self.cfg.hide_text:
            word["text"] = self.tok.decode([token_id])   # training mode only
        return {"type": "frame", "step": self.tracker.step, "t": time.time(),
                "width": self.tracker.n_columns, "threads": threads, "started": started, "ended": ended,
                "links": links, "candidates": candidates, "word_links": list(wlinks),
                "word": word, "end": is_end}

    def set_view(self, width: Optional[int], layer_filter: Optional[int]):
        """[NEW v1.1] Change the column count or layer filter; threads re-seat next step."""
        self.cfg.width, self.cfg.layer_filter = width, layer_filter
        self.tracker = ThreadTracker(self.cfg, n_columns=columns_for(self.cfg), step=self.tracker.step)

    def set_steer(self, op: SteerOp):
        if op.mode == "release":
            self.hooks.steer.pop((op.layer, op.feature), None)
        else:
            self.hooks.steer[(op.layer, op.feature)] = op


# ---------------------------------------------------------------------------
# 7. Pacing + WebSocket server
# ---------------------------------------------------------------------------


class Pacer:
    """[NEW v1.1] Real time by default, slow down to read.
    realtime: the next step starts as soon as the last one is sent (tens of
              steps a second on a 24 GB GPU for Gemma 3 4B; my estimate).
    live:     steps_per_sec steps each second (10, 3 or 1 in the renderer).
    tap:      one step per 'advance' (pause = tap with no advance)."""

    def __init__(self, mode: str = "realtime"):
        self.mode = self.chosen_mode = mode
        self.waiting_for_prompt = False
        self.steps_per_sec = 1.0
        self.pending = asyncio.Event()

    async def wait_turn(self):
        if self.mode == "tap":
            await self.pending.wait()
            self.pending.clear()
        elif self.mode == "live":
            await asyncio.sleep(1.0 / max(0.05, self.steps_per_sec))
        else:
            await asyncio.sleep(0)   # realtime: yield so incoming messages are still read


async def serve(cfg: Config):
    """[PROVEN] FastAPI WebSocket. Client messages:
        {"type":"prompt","text":"..."}
        {"type":"advance"}
        {"type":"pace","mode":"realtime"|"live"|"tap","steps_per_sec":1.0}
        {"type":"view","width":16|32|64|null,"layer":null|17}        (null width = all)
        {"type":"steer","layer":17,"feature":1234,"mode":"boost"|"dampen"|"pin"|"release","strength":4.0}
    """
    import uvicorn
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect

    app = FastAPI()
    session = GlyphrainSession(cfg)

    @app.websocket("/rain")
    async def rain(ws: WebSocket):
        await ws.accept()
        pacer = Pacer(cfg.default_pace)

        async def reader():
            while True:
                msg = json.loads(await ws.receive_text())
                kind = msg.get("type")
                if kind == "prompt":
                    session.add_prompt(msg["text"])
                    if pacer.waiting_for_prompt:          # v1.1: back to the reader's chosen speed
                        pacer.mode, pacer.waiting_for_prompt = pacer.chosen_mode, False
                    pacer.pending.set()
                elif kind == "advance":
                    pacer.pending.set()
                elif kind == "pace":
                    pacer.mode = pacer.chosen_mode = msg.get("mode", pacer.mode)
                    pacer.waiting_for_prompt = False
                    pacer.steps_per_sec = float(msg.get("steps_per_sec", pacer.steps_per_sec))
                    pacer.pending.set()
                elif kind == "view":
                    w, layer = msg.get("width"), msg.get("layer")
                    session.set_view(int(w) if w else None, int(layer) if layer is not None else None)
                elif kind == "steer":
                    session.set_steer(SteerOp(int(msg["layer"]), int(msg["feature"]),
                                              msg["mode"], float(msg.get("strength", 4.0)),
                                              float(msg.get("pin_value", 0.0))))

        async def writer():
            while True:
                await pacer.wait_turn()
                if session.input_ids is None:
                    await asyncio.sleep(0.05)   # nothing to run until the first prompt
                    continue
                frame = await asyncio.to_thread(session.step)
                await ws.send_text(json.dumps(frame))
                if frame["end"]:
                    pacer.mode, pacer.waiting_for_prompt = "tap", True   # wait for the next prompt

        try:
            await asyncio.gather(reader(), writer())
        except WebSocketDisconnect:
            pass

    server = uvicorn.Server(uvicorn.Config(app, host=cfg.host, port=cfg.port, log_level="info"))
    await server.serve()


if __name__ == "__main__":
    asyncio.run(serve(Config()))
