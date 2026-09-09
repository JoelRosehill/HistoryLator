# HistoryLator

Digitizing and translating a handwritten Baltic German family memoir, with
fidelity to the writer rather than fluency as the goal.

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
| 0 capture | Guide written, quality gate pending |
| 1 restore | Working and tested |
| 2 layout | Not started |
| 3 htr | Not started |
| 4 adjudicate | Not started |
| 5 verify | Not started |
| 6 train | Not started |
| 7 compose | Not started |
| 8 translate | Not started |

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
```

Before photographing anything, read `docs/capture-guide.md`. Capture quality
dominates every downstream choice, and it is the only stage that cannot be
redone without the book in front of you.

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
