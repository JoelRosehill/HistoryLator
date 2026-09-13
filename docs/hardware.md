# Hardware

**VRAM is the only number that decides which models can run. System RAM does
not add to it.** See docs/vision-models.md for the budget on an 11 GB card and
for which vision engines actually exist and fit.

Run `make doctor` before a long run. It compares the configured profile against
the machine and reports what will not fit, which is cheaper than discovering it
on page 90.

## Profiles

| | Full (`config/project.yaml`) | Lite (`config/lite.yaml`) |
| --- | --- | --- |
| VRAM needed | 22 GB | 11 GB |
| RAM needed | 32 GB | 16 GB |
| Segmentation | Kraken, 1 GB | same |
| Faithful reading | Kraken McCATMuS, 3 GB | same |
| Second reading | Qwen3-VL-30B-A3B-AWQ, 18 GB | Qwen3-VL-8B-AWQ, 6 GB |
| Tiebreak | DeepSeek vision API | same |
| Translation | TildeOpen-30B Q4_K_S, 18 GB | DeepSeek text API |
| Critique | EuroLLM-9B, 7 GB | DeepSeek text API |
| Cost for the book | free | about $0.30 |

Stages run one model at a time and release it before the next loads, so the
number that matters is the largest single model, not their sum.

```
HISTORYLATOR_CONFIG=config/lite.yaml make doctor
HISTORYLATOR_CONFIG=config/lite.yaml make all
```

## What lite mode actually costs you

The second reading drops from a 30B vision model to an 8B one, which reads
handwriting less well. It is worth being precise about where that lands.

The 8B will disagree with Kraken more often. Every disagreement goes to a
human. So the cost is **reviewer time, not fidelity**: nothing wrong reaches the
text that would not have reached it on the larger model, there is simply more
to check. The guards, the protected lexicon and the diplomatic transcription all
behave identically.

Fine-tuning narrows the gap rather than widening it. Once Kraken is trained on
this hand it carries most of the reading, and the vision engine matters less
with every retraining round.

Translation is the reverse: the API is *better* than what the full profile runs
locally for Latvian, not worse, and it costs about thirty cents for the whole
book. Only text is sent. Page images never leave the machine.

## Turing cards: set float16

The RTX 2080 Ti and every other Turing card has compute capability 7.5, which
means **no bfloat16**. vLLM defaults to bf16 for most modern checkpoints and
crashes *after* the weights are loaded, with an error that does not point at the
cause.

`config/lite.yaml` sets `dtype: float16` for exactly this reason. If you write
your own profile for a Turing card, set it too. `make doctor` checks.

Pascal cards (GTX 1080 Ti, compute 6.1) have no int4 tensor cores either, so
AWQ runs slowly. Prefer GGUF through llama.cpp there.

## API keys

Keys are read from the environment, never from config, because config is
committed to git and this repository gets shared with family.

```
export DEEPSEEK_API_KEY=sk-...
```

Without it the tiebreaker stands down and leaves disputed lines unresolved,
which is a valid way to run: those lines simply go to the reviewer instead.
Translation, in the lite profile, does need the key.

## Running with no GPU at all

Everything through adjudication works on CPU: capture, restoration,
segmentation, Kraken, alignment, the guards, the review tool, ingest, compose.
Only the vision engine needs a card. Running Kraken alone gives a single
opinion with no ensemble, so every line goes to review unverified, but the text
that comes out is still faithful.

To exercise the whole pipeline with no GPU and no network, use
`config/offline.yaml`, which fills every engine slot with a replay engine.
