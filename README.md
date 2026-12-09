# Glyphrain v1.5 reference code

## What changed in v1.5

A dictionary-only revision. The share page, reference code, phrase books and thought map are the same as v1.4.

- New Volume L, Layers and branches, in the Glyph dictionary (`dictionary/`). It explains the three marks that change on a thought glyph: the layer notch (which of the 4 read layers, 9, 17, 22 or 29 of Gemma 3 4B's 34, the feature came from, and what tends to live at that depth), the branch (rising, steady or fading against the glyph above it in the same column) and brightness (4 strength steps against the strongest idea in the step). It has a 34-layer strip, the Dallas to Austin chain from thesis section 2.3 drawn as one column, and a practice quiz.
- Volume T's mark table now points to Volume L and gives the notch layers as layer numbers.
- Known gap: the reference pipeline sends the notch (`layer_band`) and strength but not the branch, so only the share page draws branches for now.

## What changed in v1.4

- Two glyph kinds. Upright glyphs (a vertical stem) are features, and all 1,048,576 of their shapes are now used for thinking. Square glyphs (a centre cross in a faint frame, 40 half-stroke slots) are words and short phrases.
- Phrase books (`phrasebooks/`). Seven starter books, 964 phrases: Everyday, Coding, Medicine and health, Construction, Marketing and web design, Aviation, Money and business. A square's top-left quadrant names the book, the top-right the kind of entry (statement, question, action, link, thing, measure, single word), and the bottom half a 20-bit rank where the most common phrases get the fewest strokes. Unknown words are spelled out, 5 letters per square, with an X in the book corner. The encoder keeps the fewest squares; ties go to the topic book, then Everyday. Starter phrases were hand-picked and ranked as stand-ins: rebuild real books from the model's own answers with `build_books.py --generate` then `--mine`. Books are frozen and versioned.
- Thought map (`thoughts/`). An upright glyph's quadrants are a path into the feature dictionary: top-right = family (32), top-left = sub-family, bottom-right = group, bottom-left = exact feature. Index i maps to the i-th 5-bit value sorted by stroke count, so the commonest families get the simplest shapes. The family and sub-family names are a draft taxonomy (`families_src.txt`), not yet filled from real feature labels.
- Glyph dictionary (`dictionary/`). Volume 0 (the parts of both glyph kinds), Volume T (reading upright thought glyphs, the 32 families, quizzes, a random reader) and Volumes 1 to 7 (one per phrase book, searchable, with quizzes).
- Share page (`share/`). Candidates are gold squares; chosen ones join a written row that expands into words; tapping a rival before it locks steers to it (shown in coral). A Leftover view shades what the rain does not show and gives rough counts per layer.
- `glyphrain_pipeline.py` and `rain.html` are unchanged from v1.3 apart from their header notes; the v1.4 rain lives in the share page for now. Wiring squares into the live pipeline means encoding each chosen token run with the `Codec` in `build_books.py`.

### Rebuilding the pages

`dictionary/index.html` and `share/index.html` are built from their `index.template.html`: replace `/*__BOOKS__*/null` with the contents of `phrasebooks/books.json` and, in the dictionary, `/*__THOUGHTS__*/null` with `thoughts/families.json` (escape `</` as `<\/`).

## What changed in v1.3

- No scrolling. Glyphs stay where they form. Each column is one chain of thought: it starts at the top, and each step adds one glyph below the last, until the thought is done (4 glyphs or 20, wherever on the screen that ends).
- The next glyph in a chain is the active feature that the last glyph fed most, by a quick score: last activation x (its decoder direction . the candidate's encoder direction). That skips attention and MLPs, so which idea comes next is an estimate, not a trace (`successor_scores`, `ChainTracker`).
- A chain ends when no feature is fed enough (`chain_threshold`), at the bottom row (`rows`, sent by the renderer), or when its last glyph pushes a candidate word hard enough (`word_end_threshold`): then the flat gold word glyph is its last glyph, framed if chosen.
- Older glyphs fade as the chain grows; a finished chain stays `hold_steps`, fades out, and its column clears for a new chain that starts with the strongest feature not already on screen.
- Clearer lines with a dark edge: white = one idea feeding another (shown for a few steps), solid coral = pushes toward a word, dashed blue = pushes against it. Lines stay between nearby columns.
- Frame schema: `grow` / `ended` / `cleared` replace `threads` / `started` / `ended`; candidates carry `row`. The view message carries `rows`.

## What changed in v1.2

- Thinking and composing in one rain. Upright (vertical-heavy) glyphs are features; flat (horizontal-heavy) glyphs are the top 3 candidate next words. Words fall in the same columns as the thinking, not in a separate band.
- Rebalanced glyph shape. Each quadrant now has 2 horizontal bars, 2 vertical uprights and 1 diagonal (slot order: top bar, middle bar, inner upright, outer upright, diagonal). Glyph class = vertical-heavy if V > H, horizontal-heavy if H > V, even otherwise (the stem is not counted). Counts, checked in `glyph_codebook.py`: 421,328 vertical-heavy, 421,328 horizontal-heavy, 205,920 even. Features use the vertical class (fits a 262k SAE), tokens the horizontal class (fits Gemma 3's ~262k vocabulary), even glyphs stay free for links and markers.
- A word glyph appears faint, brightens as its probability grows and more features push it, and locks in (framed, with a flare) when chosen.
- Live feature-to-word links from direct logit attribution: coral pushes toward the word, blue pushes against it, thickness is strength. Feature-to-feature links stay as the slower estimate (muted green).
- Honest limit: clear planning mostly shows for the next word or two. The exception is planning ahead for a rhyme (Anthropic, "Tracing the thoughts of a large language model", Mar 27 2025).
- Kept from v1.1: real time by default with 10/3/1/pause/step, columns 16/32/64/all plus layer filter, reduced motion, short marks on narrow columns.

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
| glyphrain_pipeline.py | Model + SAEs + hooks + top-k + word attribution + chain tracking + quick links + steering + pacing + WebSocket server. | No |
| rain.html | Canvas renderer: chains that grow down in place. Connects to the server; falls back to a demo feed of made-up chain frames if none is running. | Yes (any browser) |
| requirements.txt | Python packages. | n/a |
| phrasebooks/build_books.py | [NEW v1.4] Phrase books and square glyphs: build `books.json`, encode and decode text, mine phrases from a corpus. | Yes (standard library) |
| phrasebooks/books_src.txt, books.json | The 7 starter books (source and frozen build). | n/a |
| thoughts/families_src.txt, families.json | [NEW v1.4] Draft family map for upright thought glyphs. | n/a |
| dictionary/ | [NEW v1.4, Volume L in v1.5] Glyph dictionary page and template. | Yes (any browser) |
| share/ | Shareable thesis page with the v1.4 demo rain, and its template. | Yes (any browser) |

## Pipeline per token step

1. [PROVEN] Forward pass of a local open model (Gemma 3) with a KV cache; text is never shown.
2. [PROVEN] Forward hooks capture the residual stream after 4 chosen layers.
3. [PROVEN] Gemma Scope 2 SAEs encode each capture into sparse feature activations.
4. [PROVEN] Keep the top-k features per layer (64, which covers the 30-60 usually active). [NEW] Optional layer filter.
5. [PROVEN] Top 3 candidate next words from the softmax; the top one is chosen (greedy).
6. [PROVEN method, NEW use] Direct logit attribution for each candidate: activation x (decoder row . unembedding row) x (1 + final-norm weight) / final RMS. A pre-hook on the final norm captures the RMS. This counts only the direct path to the output, so it is strongest for deeper layers.
7. [NEW, approximate] Chain tracker: each growing chain adds the active feature its last glyph fed most (activation x decoder . encoder), or ends in a word its last glyph pushes hard, or ends. Empty columns start new chains with the strongest feature not on screen.
8. [NEW, approximate] Quick links between layers in the same step: activation x (decoder . encoder), drawn as white lines between nearby chains.
9. [NEW] Glyph mapping: codebook lookup + state (strength, layer band); word glyph from the horizontal class.
10. [PROVEN] Send one JSON frame over a WebSocket.
11. [NEW] Browser canvas draws the rain; the reader's tap/swipe/hold goes back as steering.
12. [PROVEN tool, NEW use] Replay mode: full attribution graph with circuit-tracer, drawn over the replayed rain.

## Frame schema (server -> browser)

```json
{
  "type": "frame", "step": 42, "t": 1765242000.0, "width": 32, "rows": 18,
  "grow": [{"col": 5, "row": 3, "key": [17, 1234], "glyph": 381204, "kind": "thought",
            "fed_by": [9, 501], "w": 2.7, "strength": 3, "layer_band": 1, "label": null},
           {"col": 7, "row": 6, "key": [-1, 1234], "glyph": 9117, "kind": "word",
            "fed_by": [22, 88], "w": 1.4, "strength": 2, "layer_band": null, "label": null}],
  "ended": [7], "cleared": [12],
  "links": [{"from": [9, 501], "to": [17, 1234], "w": 1.1}],
  "candidates": [{"token_id": 1234, "glyph": 9117, "col": 7, "row": 6, "p": 0.62,
                  "strength": 2, "chosen": true}],
  "word_links": [{"from": [17, 1234], "to": 1234, "w": 1.9}],
  "word": {"glyph": 9117, "token_id": 1234},
  "end": false
}
```

`grow` holds one new glyph per chain that grew this step; `row` 0 starts a new chain. Glyphs never move once drawn. `ended` lists columns whose chain finished (the renderer fades them out); `cleared` lists columns that emptied. A candidate has `col`/`row` only when a chain ends in it.
`word_links.w` is signed: positive pushes toward the word (coral), negative pushes against it (blue). `text` is added to a candidate only in training mode.

## Messages (browser -> server)

```json
{"type": "prompt", "text": "..."}
{"type": "advance"}
{"type": "pace", "mode": "realtime"}
{"type": "pace", "mode": "live", "steps_per_sec": 3}
{"type": "pace", "mode": "tap"}
{"type": "view", "width": 32, "layer": null, "rows": 18}
{"type": "steer", "layer": 17, "feature": 1234, "mode": "boost", "strength": 4.0}
```
Pace: `realtime` (default) runs as fast as the model, `live` runs `steps_per_sec`, `tap` pauses and waits for `advance`.
View: `width` is 16, 32, 64 or null for all; `layer` is a hooked layer number or null for all; `rows` is how many glyph rows fit the screen.
Steer: `mode` is boost, dampen, pin or release.

## Before first run (TODO list in the code)

- Check the Gemma Scope 2 release name and SAE id pattern in the SAELens registry.
- Check the four layer numbers on the Gemma Scope 2 model card.
- Check the decoder-layer path for your model class (`find_decoder_layers`).
- Tune `on_threshold`, `chain_threshold`, `word_end_threshold` and the steering strength per SAE.
- `FinalRMS.gain()` uses Gemma's (1 + weight) norm; change it for other model families.
- Measure real steps a second on your GPU; the ~30 figure is an estimate.
