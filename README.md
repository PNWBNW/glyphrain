# Glyphrain v1.2 reference code

## What changed in v1.2

- Thinking and composing in one rain. Upright (vertical-heavy) glyphs are features; flat (horizontal-heavy) glyphs are the top 3 candidate next words. Words fall in the same columns as the thinking, not in a separate band.
- Rebalanced glyph shape. Each quadrant now has 2 horizontal bars, 2 vertical uprights and 1 diagonal (slot order: top bar, middle bar, inner upright, outer upright, diagonal). Glyph class = vertical-heavy if V > H, horizontal-heavy if H > V, even otherwise (the stem is not counted). Counts, checked in `glyph_codebook.py`: 421,328 vertical-heavy, 421,328 horizontal-heavy, 205,920 even. Features use the vertical class (fits a 262k SAE), tokens the horizontal class (fits Gemma 3's ~262k vocabulary), even glyphs stay free for links and markers.
- A word glyph appears faint, brightens as its probability grows and more features push it, and locks in (framed, with a flare) when chosen.
- Live feature-to-word links from direct logit attribution: coral pushes toward the word, blue pushes against it, thickness is strength. Feature-to-feature links stay as the slower estimate (muted green).
- Honest limit: clear planning mostly shows for the next word or two. The exception is planning ahead for a rhyme (Anthropic, "Tracing the thoughts of a large language model", Mar 27 2025).
- Kept from v1.1: real time by default with 10/3/1/pause/step, columns 16/32/64/all plus layer filter, reduced motion, streaks on narrow columns.

## What changed in v1.1

- Real time by default, slow down to read. The server streams every step as fast as the model runs (about 30 steps a second for Gemma 3 4B on a 24 GB GPU, my estimate). The reader can pick 10, 3 or 1 step a second, pause, or step one at a time.
- Columns setting: 16, 32 (default), 64 or all active features (about 200 across the 4 layers), plus a filter to show one layer. When the columns are full, a stronger new feature takes the weakest thread's column.
- Clearer glyph states: bigger trend branch and layer notch, drawn bright, and a white flash when a glyph's strength level changes. Columns narrower than 9px draw as streaks.
- A column keeps the same glyph while its feature stays active, because the glyph is that feature's identity. Change shows in brightness, the marks, the flash, and columns starting and ending.

Companion code for the thesis "Glyphrain: Reading Neuralese in Real Time".
This is a skeleton to build from, not a finished app. Parts are marked
[PROVEN] (existing tools and published methods) or [NEW] (this proposal).

## Files

| File | What it is | Runs without a GPU? |
| --- | --- | --- |
| glyph_codebook.py | Feature/token -> glyph. Features go to the vertical-heavy class (meaning-sorted so related features share glyph quadrants), tokens to the horizontal-heavy class. `glyph_class`, `class_counts` check the split. `python glyph_codebook.py` writes a sample sheet. | Yes (numpy) |
| sample_glyphs.svg | Sample sheet from the line above: feature glyphs (upright) in different states and a word glyph (flat) faint, forming and framed. | n/a |
| glyphrain_pipeline.py | Model + SAEs + hooks + top-k + thread tracking + quick links + steering + pacing + WebSocket server. | No |
| rain.html | Canvas renderer. Connects to the server; falls back to a demo feed of made-up frames if none is running. | Yes (any browser) |
| requirements.txt | Python packages. | n/a |

## Pipeline per token step

1. [PROVEN] Forward pass of a local open model (Gemma 3) with a KV cache; text is never shown.
2. [PROVEN] Forward hooks capture the residual stream after 4 chosen layers.
3. [PROVEN] Gemma Scope 2 SAEs encode each capture into sparse feature activations.
4. [PROVEN] Keep the top-k features per layer (64, which covers the 30-60 usually active). [NEW] Optional layer filter.
5. [NEW] Thread tracker keeps each feature in one column while it stays active (hysteresis). Column count comes from the width setting; when full, the weakest thread is evicted.
6. [PROVEN] Top 3 candidate next words from the softmax; the top one is chosen (greedy). Word threads take columns first and are never evicted.
7. [PROVEN method, NEW use] Direct logit attribution for each candidate: activation x (decoder row . unembedding row) x (1 + final-norm weight) / final RMS. A pre-hook on the final norm captures the RMS. This counts only the direct path to the output, so it is strongest for deeper layers.
8. [NEW, approximate] Quick links between layers: activation x (decoder . encoder).
9. [NEW] Glyph mapping: codebook lookup + state (strength, trend, layer band); word glyph from the horizontal class.
10. [PROVEN] Send one JSON frame over a WebSocket.
11. [NEW] Browser canvas draws the rain; the reader's tap/swipe/hold goes back as steering.
12. [PROVEN tool, NEW use] Replay mode: full attribution graph with circuit-tracer, drawn over the replayed rain.

## Frame schema (server -> browser)

```json
{
  "type": "frame", "step": 42, "t": 1765242000.0, "width": 32,
  "threads": [{"key": [17, 1234], "col": 5, "glyph": 381204, "strength": 3,
               "trend": 1, "layer_band": 1, "label": null}],
  "started": [[17, 1234]], "ended": [[9, 77]],
  "links": [{"from": [9, 501], "to": [17, 1234], "w": 2.7}],
  "candidates": [{"token_id": 1234, "glyph": 9117, "col": 7, "p": 0.62,
                  "strength": 2, "chosen": true, "trend": 1}],
  "word_links": [{"from": [17, 1234], "to": 1234, "w": 1.9}],
  "word": {"glyph": 9117, "token_id": 1234},
  "end": false
}
```

`word_links.w` is signed: positive pushes toward the word (coral), negative pushes against it (blue). `text` is added to a candidate only in training mode.

## Messages (browser -> server)

```json
{"type": "prompt", "text": "..."}
{"type": "advance"}
{"type": "pace", "mode": "realtime"}
{"type": "pace", "mode": "live", "steps_per_sec": 3}
{"type": "pace", "mode": "tap"}
{"type": "view", "width": 32, "layer": null}
{"type": "steer", "layer": 17, "feature": 1234, "mode": "boost", "strength": 4.0}
```
Pace: `realtime` (default) runs as fast as the model, `live` runs `steps_per_sec`, `tap` pauses and waits for `advance`.
View: `width` is 16, 32, 64 or null for all; `layer` is a hooked layer number or null for all.
Steer: `mode` is boost, dampen, pin or release.

## Before first run (TODO list in the code)

- Check the Gemma Scope 2 release name and SAE id pattern in the SAELens registry.
- Check the four layer numbers on the Gemma Scope 2 model card.
- Check the decoder-layer path for your model class (`find_decoder_layers`).
- Tune `on_threshold` and the steering strength per SAE.
- `FinalRMS.gain()` uses Gemma's (1 + weight) norm; change it for other model families.
- Measure real steps a second on your GPU; the ~30 figure is an estimate.
