<h1 align="center">HistoryLator</h1>

<p align="center">
  <em>Digitizing a handwritten Baltic German family memoir and translating it into Latvian, with fidelity to the writer over fluency.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.13-3776ab?style=flat-square&labelColor=0a0a0a&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/models-ollama-8a8a8a?style=flat-square&labelColor=0a0a0a">
  <img src="https://img.shields.io/badge/task-ocr%20%2B%20translation-c89b6a?style=flat-square&labelColor=0a0a0a">
  <img src="https://img.shields.io/badge/target-latvian-9e2a2b?style=flat-square&labelColor=0a0a0a">
</p>

---

Digitizing a handwritten Baltic German family memoir and translating it into
Latvian, with fidelity to the writer rather than fluency as the goal.

## Start here

On Windows, double-click **setup.bat**. On macOS or Linux:

```
./start
```

That is the whole thing. It sets itself up the first time, which takes about a
minute, and from then on opens in a second. It prints two addresses:

```
  On this computer     http://localhost:8765
  On a phone           https://192.168.1.42:8766/scan
```

The computer address does everything: making a book, adding photographs,
scanning them, checking the German against the handwriting, and reading the
Latvian beside it. The phone address photographs pages straight into the same
queue. They are the same running program, so a page shot on the phone appears
on the computer while it is still being cleaned.

Nothing you type in it is ever lost. Close the tab, close the browser, pull the
plug: it is already saved. See docs/web-interface.md.

On the phone, frame a page, press the button, and it is on the machine and
already being cleaned before you take the next one. The phone warns once about
the certificate, because the machine signed it itself; continue past it. On the
computer, **Watch it work** shows every page moving through the layers, painted
in line by line as it is read. See docs/scanning.md and docs/live-view.md.

`./start --local` keeps everything on this computer and nothing on the network.

## What reading the handwriting needs

Photographing, cleaning and reviewing pages need nothing but the above.
Actually *reading* the handwriting needs two models, and until both are in
place the recogniser produces no text at all.

`./start` downloads the small one for you and then tells you what is still
missing. You can ask the same question any time:

```
make doctor
```

It answers in two parts. Whether this card is big enough for these models, and
whether the models are actually here. The second part used not to be asked,
which is how a machine with no weights, no packages and no vision server
reported "No problems found" and then transcribed a book into blank pages.

| What | How |
| --- | --- |
| Kraken recogniser, 16 MB | `make fetch-models`, and `./start` does it |
| Kraken and the API client | `pip install -e '.[htr]'` on the GPU machine |
| The vision model | served by vLLM; see docs/vision-models.md |

Photograph the book before any of this is ready if you like. The photographs
are the irreplaceable part and nothing else depends on the order: pages wait
in the queue, and transcription picks them up whenever the models arrive.

Two things still happen at the command line, because both are long jobs that
want a GPU rather than a browser tab:

```
make translate        # German -> raw Latvian, judged until it holds
make compare-vision   # score a vision model against the hand
```

`make help` lists every stage individually, for when something needs re-running
on its own.

## The problem this is built around

The book is roughly 100-300 pages in one consistent Latin-script cursive hand,
written into a repurposed commercial ledger. Its German is pre-1996 and
regional: `Werst`, `Dejouranten`, `Leutezimmern`, `Badstube`, `Sonnabend`. The
writer systematically avoids the eszett and writes `ss` everywhere.

Those are the words worth preserving, and they are exactly the words a language
model will silently modernize. A 2026 comparison of TrOCR against Qwen2.5-VL on
historical handwriting found the vision model scored *better* on character error
rate while performing "selective linguistic regularization and orthographic
normalization that may silently alter historically meaningful forms." A pipeline
tuned for error rate alone would look excellent and quietly rewrite the book.

So the design separates two goals that are usually conflated:

- **Fidelity** — the German output matches the ink, archaisms included.
- **Traceability** — every output character is anchored to a pixel region.

## How it works

Two local engines read the same line crops, chosen for opposite failure modes: a
character-level HTR model with no language model, which cannot normalize, and a
vision-language model, which reads damaged script well but does normalize. Where
they agree, confidence is high. Where they disagree, a cheap API votes on the
single cropped line, and what remains goes to a human. Every human decision
becomes training data, and after about thirty verified pages the HTR model is
fine-tuned on this specific hand, which collapses the disagreement rate.

Total API spend for the whole book is under a dollar, because only disputed
lines are ever sent.

## Status

| Stage | State |
| --- | --- |
| 0 capture | Working and tested |
| 1 restore | Working and tested |
| 2 layout | Working and tested |
| 3 htr | Orchestrated and tested; needs a GPU and models for real readings |
| 4 adjudicate | Working and tested |
| 5 review | Working and tested |
| ingest | Working and tested |
| 7 compose | Working and tested |
| 8 translate | Runs live; three-stage judge loop, see docs/verify-loop.md |
| evaluate | Working and tested |
| 6 train | Not started; needs about thirty verified pages first |
| fluency | Deferred by design, see below |

Every stage also runs on its own from the command line:

```
make all                              # capture -> ... -> review
make ingest FILE=review-p0054.json    # answers -> verified text + training data
make compose                          # verified lines -> paragraphs
make translate                        # German -> raw Latvian, judged until it holds
make evaluate                         # CER/WER, held-out pages only
```

Page 54 is the only page photographed so far and is the fixture for all of it.
How its lines are found and cut out is documented in docs/line-tracing.md,
and how a crooked photograph is put square in docs/image-correction.md.
Nothing has been transcribed by a real model yet: `groundtruth/p0054.txt` is a
first pass I read by eye, and the Latvian in `data/07_translation/lv_raw/` is
likewise mine. Both are labelled as such.

To exercise the pipeline with no GPU and no network, point at the offline
config, which fills every engine slot with a replay engine:

```
HISTORYLATOR_CONFIG=config/offline.yaml make all
```

## Latvian

The memoir describes a Baltic German estate in what is now Latvia, so Latvian has
native words for this world where English needs approximations.

| German | Latvian | English |
| --- | --- | --- |
| Gutshof | muiža | "manor estate" |
| Badstube | pirts | "bathhouse" |
| Knecht / Magd | kalps / kalpone | "farmhand" / "maidservant" |
| Riege | rija | "drying barn" |

`Riege` is the clearest case: the German is itself a Baltic borrowing, so the
Latvian restores the original rather than translating away from it.

Enforcement has to be morphology-aware. Latvian declines heavily, so checking for
`kalps` would reject a correct translation saying `kalpiem`. Each glossary term
carries an invariant stem and matching runs on that. Correctly inflected Latvian
passes; paraphrase into `sauna` or `strādnieki` is caught, with every substituted
term named.

Raw and fluent are separate artifacts on purpose. Smoothing and translating at
once lets a fluent rewrite bury a mistranslation, and once buried it gets
verified as correct. So the fluency pass runs later, over verified raw text only.

## The red channel

The ledger's ruling is printed red-orange and the ink is blue-black. Red ruling
reflects strongly in the red channel and so sits near paper white there, while
the ink absorbs red and stays dark. Measured on page 54, the red channel
separates ink from ruling **52% better** than a standard luminance conversion,
and the ruling all but disappears without a single morphological operation.

This is asserted as a test, not a comment, in `tests/test_restore.py`.

## Getting started

```
pip install -e ".[dev]"
make test
make restore          # data/00_raw -> data/01_normalized
make layout           # -> line crops in data/02_layout
make review           # -> one HTML file to send to your reviewer
```

Before photographing anything, read `docs/capture-guide.md`. Capture quality
dominates every downstream choice, and it is the only stage that cannot be
redone without the book in front of you.

## Hardware

Two profiles. Run `make doctor` first; it compares the profile against the
machine and reports what will not fit.

| | Full | Lite |
| --- | --- | --- |
| VRAM | 22 GB | **11 GB** |
| RAM | 32 GB | 16 GB |
| Second reading | Qwen3-VL-30B-A3B-AWQ, 18 GB | Qwen3-VL-8B-AWQ, 6 GB |
| Translation | TildeOpen-30B, 18 GB | DeepSeek text API |
| Cost | free | about $0.30 for the book |

```
HISTORYLATOR_CONFIG=config/lite.yaml make doctor
HISTORYLATOR_CONFIG=config/lite.yaml make all
```

Stages run one model at a time and release before the next loads, so what
matters is the largest single model, never the sum.

**Lite mode costs reviewer time, not fidelity.** The smaller vision model reads
handwriting less well, so it disagrees with Kraken more often, and every
disagreement goes to a human. Nothing wrong reaches the text that would not have
reached it on the larger model; there is simply more to check. Fine-tuning
narrows the gap, since a Kraken trained on this hand carries most of the reading.

Translation is the opposite: the API produces *better* Latvian than the local
model the full profile uses, for about thirty cents. Only text is sent; page
images never leave the machine.

**Turing cards must set `dtype: float16`.** The RTX 2080 Ti has no bfloat16,
vLLM defaults to bf16, and the run dies after the weights are loaded with an
error that does not point at the cause. `config/lite.yaml` sets it. See
`docs/hardware.md`.

API keys come from the environment, never from config, because config is in git.

## Layout

```
config/project.yaml     pipeline settings, model choices, thresholds
config/glossary.yaml    protected lexicon and the writer's orthographic habits
data/00_raw/            camera originals (not tracked)
data/05_verified/       human-confirmed German (tracked; the expensive output)
groundtruth/            verified line pairs for fine-tuning
docs/capture-guide.md   printable checklist for the photography session
```

`config/glossary.yaml` is a living document. Every period term the verifier
rules on should end up in it, where it becomes both immune to correction and a
fixed instruction to the translator.
