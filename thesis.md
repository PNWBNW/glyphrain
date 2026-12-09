# Glyphrain: Reading Neuralese in Real Time

Dec 9, 2026 · Joshua Day

## Abstract

Glyphrain lets a person read an open-weights language model's internal thinking as it happens, as glyph rain, with no written text in between. Each column of rain is one chain of thought: it starts at the top, and each glyph forms below the one before it as the idea that glyph fed most, until the thought is done. Glyphs never move; older ones fade, and a finished column clears for a new thought. Each glyph names a feature, its brightness shows how strongly it fires, and lines between columns show one idea feeding another. The rain runs at the model's real pace by default, a speed dial slows it down to read single glyphs, a tap or swipe on a column boosts or dampens that idea, and a prompt can be typed at any time. Among the thinking, the answer takes shape too: the top three candidate next words appear as gold square phrase glyphs at the ends of chains, brighten as features push them, and lock in when one is chosen, with lines showing which features pushed toward or against each word.

Most of the parts already exist and are free to use: open models (Gemma 3), feature dictionaries for every layer of those models (Gemma Scope 2, Dec 2025), libraries that read and nudge those features (SAELens, nnsight), and tools that trace which feature feeds which (Anthropic's circuit-tracer, Neuronpedia). What is new here is the glyph language, the chain-of-thought rain, the live pacing, the words forming at the ends of thoughts, and the touch-based steering. Section 8 lists every building block, and reference code (v1.4) sits beside this document.

Scope: this is a thesis and a build guide, not a finished app. Parts marked **Proven** are existing, tested tools; parts marked **New** are this proposal and still need testing.

Version 1.1 (December 9, 2026): the rain now runs at the model's real pace by default, with speed, column and layer settings to slow it down or narrow it, and glyph state changes are easier to see.

Version 1.2 (December 9, 2026): thinking and composing now run in one rain. Upright glyphs are the model's features, flat glyphs are the words it is getting ready to write, and live links show which features push each word forward or hold it back.

Version 1.3 (December 9, 2026): the rain no longer scrolls. Glyphs stay where they form, each column is a chain of thought that grows down and stops when the thought is done, older glyphs fade from the top, and a finished column clears for a new one. Lines are clearer: white for one idea feeding another, solid coral toward a word, dashed blue against it, each with a dark edge.

Version 1.4 (December 9, 2026): words and phrases now have their own glyph, a square with a centre cross, chosen from seven starter phrase books (Everyday, Coding, Medicine and health, Construction, Marketing and web design, Aviation, Money and business). Chosen phrases land in a written row of squares that expands into words with one tap. A glyph dictionary explains every mark, with Volume T for reading the upright thought glyphs and one volume per phrase book. The rain can now use all 1,048,576 upright shapes for thinking, and a Leftover view shows how much of the model's activity the rain leaves out.

## 1. The problem: AI reasoning is moving out of reach

A language model does its real work as long lists of numbers inside the network, and only turns them into words at the very end. People have started calling that internal state "neuralese": the model's own language, which no person can read.

Today we watch a model think mostly by reading the words it writes. That view is getting worse, not better. Research models like Meta's Coconut ([Hao et al., 2024](https://arxiv.org/abs/2412.06769)) skip the words entirely and feed their internal state straight back into themselves, step after step. If that approach spreads, the written trail disappears and the reasoning becomes fully hidden.

Glyphrain asks a direct question: can a person learn to read the internal state itself, live, the way a musician reads a score, and talk back to the model in the same language?

## 2. Why words are not the full picture

Written reasoning is a narrow window onto the model. Three gaps matter here.

- **Words compress.** Each word token is one pick from a vocabulary of a few hundred thousand, about 17 to 18 bits. The internal state behind it holds thousands of numbers per layer, across dozens of layers.
- **Words come last.** The model weighs several options internally before it commits to one word. Coconut's authors found its internal thoughts held several possible next steps at once, like a breadth-first search, which a single written sentence cannot show.
- **Words can drift from the real reason.** A written explanation is itself an output. It can sound right while the internal computation took a shortcut.

Interpretability research has built a better window. A sparse autoencoder (SAE) takes the internal state at one layer and breaks it into a short list of active "features" out of a large dictionary. Many features mean one recognizable thing, such as "a date", "Golden Gate Bridge" or "the answer is a negative number". At any token, only a few dozen features per layer are active. That short list is what Glyphrain draws.

### 2.1 What a feature actually is

Inside the model, every token is carried by a list of numbers, about 2,560 of them in Gemma 3 4B. This list is called the residual stream. Each layer reads it and adds to it. On its own the list is hard to read, because each number takes part in many ideas at once.

A sparse autoencoder (SAE) is trained to rewrite that list as a short sum of known directions. Each direction is a feature, and each feature has two halves:

- **A detector (the encoder):** a pattern it looks for in the residual stream. How well the current state matches sets the feature's activation, a number that is zero most of the time.
- **A push (the decoder):** a direction it adds back into the stream when it fires. Later layers read that push.

A Gemma Scope 2 SAE has from 16,384 to about a million features, and only about 30 to 60 of them fire for a given token at a given layer. That sparsity is what makes the state readable.

Features are not neurons. A model holds far more concepts than it has numbers by letting them share space at slight angles, which is called superposition (Elhage et al., 2022). The SAE pulls them back apart into separate directions.

A feature has no name of its own. Its label comes from auto-interpretation: a language model reads the passages where the feature fires most strongly and writes a short description, such as "mentions of Texas" or "about to name a city". Neuronpedia publishes these labels for Gemma Scope. A label describes the strongest cases, so it can miss what the feature does when it fires weakly.

Features are also handles the model really uses, not just a way of reading it. In Scaling Monosemanticity (Templeton et al., 2024), turning up a single "Golden Gate Bridge" feature made Claude 3 Sonnet bring the bridge into almost every answer. That result is the basis for steering in Glyphrain: pushing on a thread pushes on something the model acts on.

### 2.2 How features build a thought, layer by layer

Features at different depths tend to do different jobs. As a rough pattern seen across many studies:

- **Early layers:** the tokens themselves, spelling, word pieces and simple grammar.
- **Middle layers:** concepts and entities, such as a place, a person, a mood or a fact about the world.
- **Late layers:** plans for the output, such as "say a capital city" or "end the line on a rhyme".

A thought is a chain across these depths. One feature's push lines up with a later feature's detector, so when the first fires it helps the second fire. Circuit tracing measures these links and draws them as an attribution graph. Several features firing together work like a chord: the meaning sits in the combination, not in any one of them.

This is what the rain draws. Each upright glyph is one feature. Its shape comes from what the feature means, because the family, sub-family and group quadrants place it in the thought map. Its notch marks the layer it was read at, its brightness is its activation, and the lines between glyphs are the attribution links. A column growing downward is a chain that runs from early, concrete features toward a late "say this" feature, which hands off to a flat word glyph.

### 2.3 Worked example: from Dallas to Austin

Anthropic traced this prompt in Claude 3.5 Haiku (Lindsey et al., 2025): "Fact: the capital of the state containing Dallas is". The model answers "Austin" through a two-step chain inside a single forward pass. It does not write the middle step down. The table shows that chain as Glyphrain would draw it. The features are described in words, the families come from the draft thought map, and a run on Gemma would find its own versions of these features.

| Depth | Feature that fires | Glyph family | What the reader sees |
|---|---|---|---|
| Early | Dallas, the word and the city | Places | A place glyph lights up at the top of a column |
| Early | capital, in the sense of a seat of government | Society and politics | A second column starts beside it |
| Middle | Texas | Places | Forms under Dallas, joined by a white idea line |
| Middle | looking for a state's capital | Society and politics | Brightens as the capital and Texas threads feed it |
| Late | say Austin | Places, late-layer notch | Forms where the two columns meet |
| Output | the word "Austin" | Flat word glyph | Brightens and locks in, with solid coral lines from say Austin |

The same study showed that the middle step is real. When the researchers turned the Texas features down and turned California features up, the model answered "Sacramento". In Glyphrain that is a swipe on the Texas thread, and the reader would watch the answer change before any word is written.

These descriptions are simplified. Many weaker features fire alongside the ones in the table, labels are approximate, and the links are estimates. Section 7 covers these limits.

## 3. The proposal: Glyphrain

Glyphrain turns each active feature into a glyph and lays them out as chains of thought that grow down the screen, so the screen shows what the model is weighing, how strongly, and which ideas build into which. No text is printed. The rain is the answer.

The design rests on five ideas:

1. **One column per chain of thought.** A chain starts at the top with a feature that is firing. Each step, the glyph below is the feature the one above fed most, until no feature is fed enough or the chain reaches a word. A chain may run 4 glyphs or 20. Older glyphs fade as new ones form, and a finished column clears for a new thought.
2. **Down is the next step.** Glyphs never move. Each glyph below another is the next step of the model's work (one token), so reading down a column follows one line of thought. Chains start at different times, so a row across the screen is not one step.
3. **Connectors are the compounding.** A line from one column to another shows one feature feeding the next. A row of connected columns is one compound thought, read the way a Chinese character is read from its parts.
4. **Words form at the ends of thoughts.** The answer is drawn in the same script as the thinking, at the ends of the chains that lead to it. Upright glyphs are features; gold square glyphs are candidate next phrases, and chosen ones land in a written row that expands into a paragraph. A candidate starts faint, brightens as more thoughts push it, and locks in with a frame and a flare when the model chooses it. Solid coral lines push a word forward, dashed blue lines hold it back, white lines link ideas, and thicker lines push harder, so the reader sees the thinking and the writing happen together.
5. **Real time by default, slow down to read.** The rain runs at the model's own pace. A speed dial, pause and step slow it to reading speed, a tap boosts a chain, a swipe dampens it, and a prompt box is always there as a backup.

The glyphs extend the Cistercian-derived marks from the Glyph project, in two kinds. Upright glyphs are a vertical stem with four quadrants, each holding 2 flat bars, 2 upright strokes and 1 diagonal; they name features, and all 1,048,576 of their shapes are used for thinking. Square glyphs are a centre cross inside a faint frame, with ten half-strokes in each quadrant; they name words and short phrases from a phrase book. So the eye can tell thinking (upright) from writing (square) at a glance. Section 4 shows why that alphabet is big enough, and section 8 gives the exact mapping.

## 4. The math: one glyph per feature, many glyphs per thought

One glyph cannot hold a whole thought, but a short burst of glyphs can hold the part of a thought that carries meaning. The numbers below set the sizes.

| Unit | Possible values | Information per mark |
| --- | --- | --- |
| Original Cistercian numeral | 9,999 | about 13 bits |
| Word token (Gemma 3 vocabulary, about 262,000) | 262,000 | about 18 bits |
| Glyph with 20 whole-stroke slots, any combination | 1,048,576 | 20 bits |
| A starter-book paragraph of about 45 words, in square phrase glyphs | 16 to 22 squares | about 2 to 3 words a glyph |
| Square phrase glyph: 4 quadrants of 10 half-strokes (40 slots) | about 1.1 trillion | 40 bits |
| Raw internal state, one layer of Gemma 3 4B (about 2,560 numbers at 16 bits) | astronomically many | about 41,000 bits |

**Why one glyph per thought fails.** Squeezing a 41,000-bit state into one 13-bit or even 40-bit mark throws away almost everything, worse than words already do.

**Why features fix it.** Most of those 41,000 bits are redundant. Gemma Scope 2's recommended feature dictionaries leave about 30 to 60 features active per layer per token ([Gemma Scope 2 model card](https://huggingface.co/google/gemma-scope-2-4b-it)). Naming one feature in a 64,000-word dictionary takes 16 bits, or 20 bits in a 1-million dictionary, plus a few bits for strength. So the meaningful content of one step at one layer is roughly:

```latex
50 \text{ features} \times (20 \text{ bits identity} + 2 \text{ bits strength}) \approx 1{,}100 \text{ bits}
```

That is about 60 word tokens' worth of information in one step, drawn as about 50 glyphs.

**What the reader actually sees.** Across the 4 layers Glyphrain reads, up to about 200 features are active at once. A column setting picks how many to show: 16 for learning to read, 32 by default, 64, or all of them, and a layer filter shows one layer or all four. Even 16 glyphs of 22 bits is about 350 bits per step, about 20 times what one word carries. The real limit is human reading speed, not the alphabet: at real speed the reader follows patterns, and slowing down (section 6) lets them read single glyphs.

**Where the 40-bit glyph earns its keep.** Words no longer share the 20-bit alphabet with features. Every one of the 1,048,576 upright glyphs goes to features, which covers the largest Gemma Scope 2 dictionaries without any split. The 40-bit square glyph carries the writing: its top-left corner names the phrase book, its top-right corner names the kind of entry, and its bottom half picks a phrase by its rank in that book. One square can stand for a whole phrase, so in the starter books a paragraph of about 45 words takes 16 to 22 squares instead of 45 separate marks. On the upright glyphs, the branches and notches still carry the feature's state (strength, rising or fading, which layer) without changing its name. So the outline says what the idea is, and the fine strokes say how it is doing.

## 5. Architecture

Each step flows from the model through three existing tools into four new Glyphrain parts, reaches the reader as rain, and comes back to the model as steering.

*(Diagram in the original document: Glyphrain architecture, one step, with the steering loop.)*

The top row is existing tooling, the middle row turns features into readable chains of thought, and the bottom row is what the reader sees and touches. Section 8 gives the exact settings for each box.

## 6. Reading and steering live

Glyphrain runs in real time by default and lets the reader slow down to read. At the model's own pace, about 30 steps a second on a 24 GB GPU (my estimate for Gemma 3 4B with hooks and SAEs), with each step's layers running in a few thousandths of a second, nobody reads single glyphs. The rain reads as motion instead: short thoughts flick into place and stop, long ones run down the screen, and words lock in at the ends of chains. Because the model runs locally, it can also wait between steps without losing its state, so the reader can slow it to any speed.

**Reading modes**

- **Real time (default):** the model's own pace, about 30 steps a second. A speed dial drops it to 10, 3 or 1 step a second.
- **Pause and step:** pause holds the rain, and step moves one token at a time, for close reading.
- **Replay:** step back through the rain to re-read any stretch. This is where the full, slower trace of which feature fed which (section 8) gets drawn in.
- **What changed:** the newest glyph in each chain glints as it forms, and older glyphs fade.
- **Columns and layers:** show 16 chains (for learning), 32 (default), 64 or all of them (about 200 across 4 layers), from one layer or all four. 64 and up suit a large screen; on a phone, very narrow columns turn into short marks.

**Reading the answer as it forms**

At every step the model also holds a short list of what it might write next. Glyphrain shows the candidates as gold square glyphs, each at the end of a chain of thought that pushes it hard. A square grows brighter as its chance grows and more thoughts push it, and when the model picks it, it locks in with a pale frame and its links flare. Solid coral lines mean a feature pushes toward the phrase, dashed blue lines mean it pushes against it, and white lines are one idea feeding another. Each chosen square joins the written row at the bottom of the screen, which expands into plain words with one tap, so the reader can check their reading of the squares. Tapping a rival square before it locks steers the model toward it; the demo writes a steered phrase in coral so the change shows. At real speed this reads as phrases condensing out of the thinking; slowed down, the reader can see which ideas won each phrase.

**Talking back in neuralese**

| Gesture | What it does to the model | Proven or new |
| --- | --- | --- |
| Tap a chain | Boosts that feature from this step on | Proven method (feature steering), new gesture |
| Swipe a chain away | Dampens or removes that feature | Proven method, new gesture |
| Long-press a chain | Pins it, holding its strength steady | Proven method (clamping), new gesture |
| Catch, weight, fuse, transmit (Glyphrain v1.0 Direct mode) | Pick several glyphs, set weights, combine them into one steering vector and send it | New |
| Type a prompt | Adds text to the conversation, as usual | Proven |

Steering by adding a feature's direction to the model's internal state is the same method Neuronpedia's steering tool uses by default ([Neuronpedia steering docs](https://docs.neuronpedia.org/steering)).

**Learning to read**

Reading glyph rain is a skill, like reading sheet music. A training mode shows a short plain-language label under each glyph (Neuronpedia hosts machine-written labels for Gemma Scope features) and the words of each square glyph under it. As the reader marks glyphs as learned, their labels fade out, until the rain is read on its own.

## 7. Limits and open questions

Glyphrain shows the model's features, not its whole mind, and the reader should know where the picture is thin.

- **Features are imperfect.** An SAE reconstructs the internal state only approximately, and what it misses is an "error" term that no glyph names. Some features also mean several things at once, or have labels that are wrong.
- **Live links and chains are partly estimates.** Links from features to words are computed live by direct logit attribution, which counts only a feature's direct path to the output, so it is most complete for the deeper layers. Links between features, and so which idea comes next in a chain, use a quick estimate that skips attention and MLPs, and the full trace of which feature fed which is drawn only in replay (section 8).
- **Faithful, or just plausible?** Features that look meaningful are not always the ones that caused the output. Steering a chain and watching the result is the honest test, which is why steering is built in.
- **Pure latent reasoning is not ready.** Coconut was trained on GPT-2-sized models, and no public feature dictionaries exist for it. A Dec 2025 study found Coconut's latent steps often barely changed the output when perturbed, which suggests they act more like placeholders than reasoning ([Zhang et al.](https://arxiv.org/pdf/2512.21711)). Glyphrain starts with an ordinary model whose text is hidden, and treats latent-reasoning models as later research.
- **Plans show mostly one or two words ahead.** The forming words are the model's top candidates for the very next word, so clear planning in the word layer mostly covers the next word or two. Longer plans do exist: Anthropic found a model picks a rhyme word before it writes the line that ends in it ([Tracing the thoughts of a large language model](https://anthropic.com/research/tracing-thoughts-language-model), Mar 27, 2025). In Glyphrain such a plan would show as a feature that keeps coming back in a chain across many steps, not yet as a word.
- **Human reading speed.** The model takes dozens of steps per second. At that speed a reader follows patterns, not single glyphs, so reading glyphs one by one needs the slow settings or replay. Slowing down works only for a local model, so a fast hosted model can be watched but not paused.
- **Closed models are out of reach.** Glyphrain needs the model's internal state, so it works only with open-weights models running where the reader can hook into them.
- **The phrase books are a starter set.** Seven books of 964 hand-picked phrases stand in for books built from the model's own answers, so a 45-word paragraph still takes 16 to 22 squares. Books are frozen and versioned, so a glyph always means the same phrase in a given book version.
- **The thought map is a draft.** The 32 families and their sub-families are a designed taxonomy, not yet filled from real feature labels.
- **The rain shows a small part.** Only the strongest features in a few layers get a column; the Leftover view gives a rough count of what is left out.

Open research questions for the thesis: how fast can a trained reader follow the rain, does steering by gesture change outcomes the reader intended, and do glyphs whose shapes share strokes for related meanings speed up learning?

## 8. Building blocks

Everything below is enough to build a first working Glyphrain on one desktop GPU. Reference code for each block is in this repository (README.md, glyph\_codebook.py, glyphrain\_pipeline.py, rain.html, requirements.txt, sample\_glyphs.svg, plus the phrasebooks, thoughts, dictionary and share folders). Earlier versions are in the commit history, one commit per version.

### 8.1 Parts list

| Part | Minimum | Recommended | Status |
| --- | --- | --- | --- |
| GPU | 8 GB, for Gemma 3 1B with 16k-wide SAEs | 24 GB (RTX 3090 or 4090 class), for Gemma 3 4B with four 64k SAEs | Proven |
| Model | [Gemma 3](https://huggingface.co/google/gemma-scope-2-4b-it) 1B | Gemma 3 4B instruction-tuned | Proven |
| Feature dictionaries | [Gemma Scope 2](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/), 16k width | 64k or 256k width, medium sparsity (model card's advice) | Proven |
| Feature library | [SAELens](https://decoderesearch.github.io/SAELens/dev/usage) | SAELens plus plain PyTorch hooks | Proven |
| Full traces (replay) | none | Anthropic's [circuit-tracer](https://pypi.org/project/circuit-tracer/) 0.5.5 with nnsight | Proven |
| Feature labels | none | [Neuronpedia](https://docs.neuronpedia.org/api) explanations | Proven |
| Server | Python 3.10+, FastAPI, WebSockets | same | Proven |
| Display | any modern browser, canvas | a large monitor for 64 columns or all | Proven |

Memory sizes are my estimate: Gemma 3 4B needs about 9 GB in 16-bit, and each 64k SAE about 1.3 GB at 32-bit.

### 8.2 Pipeline for one step

1. **Run one step** of the model with a cache, keeping the chosen word hidden. *Proven.*
2. **Capture** the internal state after 4 layers (about 25%, 50%, 65% and 85% depth, where Gemma Scope 2's main dictionaries sit) with forward hooks. *Proven.*
3. **Encode** each capture with its SAE into feature strengths. *Proven.*
4. **Keep the strongest features:** 16, 32 (default), 64 or all, from one layer or all four. *Proven.*
5. **Grow chains:** each growing chain adds the active feature its last glyph fed most (last activation times its decoder direction dotted with the candidate's encoder direction), ends in a candidate word its last glyph pushes hard, or ends. Empty columns start a new chain with the strongest feature not on screen. *New.*
6. **Score the top 3 next words:** take the three most likely next words (the top one is chosen) and score how hard each kept feature pushes each one, as feature strength times the dot product of its direction with the word's output row, scaled by the model's final normalisation (direct logit attribution). A positive score pushes toward the word, a negative one pushes against it. It counts only the direct path to the output, so early layers are under-counted. *Proven method, new use.*
7. **Estimate links** between layers with a quick score (feature strength times how well one feature's direction lines up with the next feature's detector). This skips what happens inside attention and MLPs, so it is approximate. *New.*
8. **Map to glyphs** with the codebook (8.3): features to upright glyphs, the text to square phrase glyphs with the phrase books, then add the state: strength, trend, layer. *New.*
9. **Send one frame** of JSON over a WebSocket, now with the candidate words and their links. *Proven.*
10. **Draw** the frame in the browser and send gestures back as steering. *New.*
11. **In replay,** run circuit-tracer in the background for the full trace and draw its links over the rain. *Proven tool, new use.*

### 8.3 Glyph-ID scheme

Each upright glyph is a vertical stem with four quadrants of 5 stroke slots each (top bar, middle bar, inner upright, outer upright, diagonal): 20 slots, so 20 bits and 1,048,576 glyphs, and all of them name features. The four quadrants are read as a path into the dictionary: the top-right quadrant names the family (one of 32, such as Code, Feelings or Money and trade), the top-left the sub-family, the bottom-right the group and the bottom-left the exact feature. Families with fewer strokes get the simplest shapes. Volume T of the glyph dictionary teaches this map. The family and sub-family names are a draft taxonomy for now; a real build would sort each model's feature labels into those families, and number groups and features per model.

| Part of the glyph | What it carries | How |
| --- | --- | --- |
| Overall shape | Thinking or writing | Upright stem = a feature; square with a centre cross = a word or phrase |
| Top-right quadrant (5 slots) | Feature family | 1st split of the dictionary into groups of related features |
| Top-left quadrant | Sub-family | 2nd split |
| Bottom-right quadrant | Group | 3rd split |
| Bottom-left quadrant | The exact feature | 4th split |
| Branch at a stroke's split point | Trend | Angled up = rising, down = fading, none = steady |
| Notch on the stem | Layer | One of 4 heights, shallow to deep |
| Brightness and line weight | Strength | 4 levels |
| Gold square, faint then bright | A phrase forming | One of the candidates for what comes next; brightness follows its chance |
| Frame around the glyph | The chosen phrase | It joins the written row at the bottom, which expands into words |
| Square's top-left quadrant | Phrase book | Which of the books the phrase comes from, one mark per book; an X here means a word spelled out letter by letter |
| Square's top-right quadrant | Kind of entry | The kind of phrase (statement, question, action, link, thing, measure or single word) |
| Square's bottom half (20 half-strokes) | The phrase | Its rank among that book's phrases of that kind; common ones get the fewest strokes |

Related features share their top-right quadrant, like a family of Chinese characters sharing a radical, so readers learn 32 families, not a million unrelated marks. The 40-slot shape (every stroke split in two, about 1.1 trillion glyphs) is no longer held in reserve: it is the square phrase glyph described in section 8.6.

### 8.4 Renderer, steering and pacing

- **Renderer:** a full-screen canvas. Each column is a chain of thought: each frame adds one glyph below the last, glyphs never move, older glyphs fade, and a finished chain fades out and clears; lines are drawn under the glyphs with a dark edge; candidate phrases form as gold square glyphs at the ends of chains, with solid coral and dashed blue lines from the features that push them, and the chosen phrase locks in with a frame and joins the written row at the bottom, which expands into words on a tap. The newest glyph in a chain glints as it forms, and its rising or fading branch and layer notch are drawn bright so its state reads at a glance. Column and layer settings choose how many chains show, and columns too narrow for a glyph turn into short marks. With no model running, the reference renderer plays a demo feed so the look can be tuned.
- **Steering:** tap adds the feature's direction (times a strength, default 4) to the model's state at that layer on every later step. Swipe sets that feature to zero; long-press holds it at its current value. Edits are applied as a difference, so the part the SAE can't explain is left alone.
- **Pacing:** the server runs at the model's full speed by default (about 30 steps a second) and streams every frame. The reader can drop to 10, 3 or 1 step a second, pause, or step one token at a time, and the model's state simply waits in memory.

### 8.5 What is proven and what is new

| Block | Status |
| --- | --- |
| Open model, hooks, SAE encoding, top-k | Proven |
| Feature steering by adding directions | Proven (Neuronpedia's default method) |
| Full traces of which feature feeds which | Proven (circuit-tracer, Neuronpedia), too slow for live |
| Chain tracking: next glyph is the idea the last one fed most | New |
| Quick live link estimate | New, approximate |
| Two glyph kinds: upright for thinking, square for phrases and meaning-sorted codebook | New |
| Text-free reading at real speed, with speed, column and layer settings | New |
| Gesture steering and Direct mode | New interface on a proven method |
| Training mode that fades labels | New |
| Top 3 next words scored by direct logit attribution | Proven method, new use |
| Words forming at the ends of chains of thought, with push and pull links | New |

### 8.6 Phrase books and square glyphs

A square glyph has 40 slots: ten half-strokes in each of four quadrants around a centre cross. The top-left quadrant names the book and the top-right the kind of entry (statement, question, action, link, thing, measure or single word). The bottom half is a 20-bit rank among that book's entries of that kind: the most common get the masks with the fewest strokes, so the shapes a reader sees most are the simplest.

The encoder splits a passage into the fewest squares it can, using phrases from any book; when two splits tie, it prefers the passage's own topic book and then Everyday. A word no book holds is spelled out, up to five letters per square, with an X in the book corner. Commas, full stops and question marks become small pause marks on the square before them, and no phrase runs across a pause. Decoding reverses this exactly, which the reference code checks on every sample.

The main source for real books is the model's own answers: run it on many prompts in one field, count the phrases it repeats, and keep the most common. A core book can come from open text, and a reader could add a personal book. Each book is frozen with a version number once published.

### 8.7 The glyph dictionary

The dictionary is a page that teaches every mark. Volume 0 explains the parts of both glyph kinds. Volume T teaches the upright thought glyphs: what each quadrant means, the trend branch, the layer notch and strength, and the 32 families with their sub-families, with a quiz and a random reader. Volumes 1 to 7 are the phrase books, one card per entry, searchable, with a quiz in each.

### 8.8 What the rain leaves out

At any moment a model like Gemma 3 has thousands of active features across its layers, and the rain shows a few dozen. The Leftover view shades everything not shown as a faint haze, marks which of the 34 layers are being read, and gives a rough count of active features left out. The counts are estimates until a real model is hooked up.

## 9. Prototype plan

The first phase needs no GPU and can start now with the reference code; each later phase starts only when the gate before it is met.

*(Diagram in the original document: prototype plan, 5 phases and 4 gates.)*

Phases 1 to 3 prove people can read the rain; phases 4 and 5 prove they can talk back and produce the measurements the thesis needs. Each phase builds only on the reference code and the tools in section 8.

## Sources

- [Gemma Scope 2 announcement](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior/), Google DeepMind, Dec 19, 2025
- [Gemma Scope 2 model card, Gemma 3 4B IT](https://huggingface.co/google/gemma-scope-2-4b-it): widths 16k to 1m, sparsity levels, SAELens loading, CC-BY-4.0
- [Gemma Scope (Gemma 2)](https://arxiv.org/abs/2408.05147v2), Lieberum et al., 2024
- [Llama Scope](https://arxiv.org/html/2410.20526v1): 256 SAEs for Llama-3.1-8B, 32K and 128K wide
- [Open-sourcing circuit tracing](https://anthropic.com/research/open-source-circuit-tracing), Anthropic, May 29, 2025
- [circuit-tracer on PyPI](https://pypi.org/project/circuit-tracer/): version 0.5.5, supported models and transcoders
- [Neuronpedia attribution graph notes](https://neuronpedia.org/graph/info)
- [Neuronpedia steering docs](https://docs.neuronpedia.org/steering) and [Neuronpedia open source announcement](https://www.neuronpedia.org/blog/neuronpedia-is-now-open-source), Mar 31, 2025
- [SAELens usage docs](https://decoderesearch.github.io/SAELens/dev/usage)
- [Coconut: Training LLMs to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769), Hao et al., Meta, 2024 ([full text](https://arxiv.org/html/2412.06769v3))
- [Do Latent Tokens Think?](https://arxiv.org/pdf/2512.21711), Zhang et al., 2025
- [Tracing the thoughts of a large language model](https://anthropic.com/research/tracing-thoughts-language-model), Anthropic, Mar 27, 2025: a model plans a rhyme word before writing the line
- [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/), Elhage et al., Anthropic, 2022: how a model holds more concepts than it has dimensions
- [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/), Templeton et al., Anthropic, 2024: features in Claude 3 Sonnet, including the Golden Gate Bridge steering result
- [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html), Lindsey et al., Anthropic, 2025: the Dallas to Austin chain and the swap to Sacramento
