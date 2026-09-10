# DeepSeek benchmark, page 54

**Conclusion: `deepseek-flash`, reasoning disabled, for every role.** Pinned in
`src/historylator/models.py`. It is also the vision engine: plain flash reads
handwriting better than DeepSeek's dedicated vision endpoint, and v4-pro cannot
read images at all.

Ten paragraphs of real verified German from page 54, translated to Latvian
through the pipeline's own prompt and checked by its own glossary and
validation. Draft pass only; the full four-pass run is roughly 3x.

| Arm | Output tokens | Seconds | Empty | Terms dropped | Failed validation | Page 54 | Whole book |
| --- | --- | --- | --- | --- | --- | --- | --- |
| flash, thinking off | 708 | 18 | 0 | 0 | 1 | $0.0010 | $0.26 |
| pro, thinking off | 1874 | 42 | 0 | 5 | 1 | $0.0014 | $0.34 |
| flash, thinking on | 22804 | 126 | 1 | 0 | 1 | $0.0073 | $1.82 |
| pro, thinking on | 32581 | 497 | 6 | 10 | 6 | $0.0101 | $2.52 |

**Flash with thinking disabled wins on every axis.** Cheapest, fastest, no
dropped terms, no empty responses.

## Thinking mode is actively harmful here

Both models default to thinking with effort `high`. For translation that is
pure cost: the model deliberates at length and then produces the same answer.

On one segment, reasoning burned 2048 output tokens and returned **an empty
answer**, because the whole budget went to `reasoning_content` before any
`content` was emitted. The same call with thinking disabled produced the
finished translation in 81 tokens. Thirty-two times fewer.

That is also how the first run of this pipeline appeared to succeed and then
silently produced nothing: `max_tokens: 1024` is below the reasoning budget, so
`content` came back empty and every translation was lost.

Two further reasons to keep it off, both from the API docs:

- Thinking mode **ignores `temperature`**, so a pipeline that sets temperature
  zero for reproducibility does not get it while thinking is on.
- Empty content with `finish_reason: length` is the signature. Worth
  recognising, because it looks like a network problem and is not.

Disable it either way, both verified to give zero reasoning tokens:

```json
{"thinking": {"type": "disabled"}}
{"reasoning_effort": "none"}
```

## Why pro loses

Pro did not translate badly. It translated **the wrong paragraph**.

On segments 5 and 6 it returned a fluent, accurate Latvian rendering of the
Sunday-journey passage from segment 3, which appears in those prompts only as
surrounding context. Nothing about the output looks wrong. It reads well and
says something the book genuinely says, three paragraphs earlier.

The glossary check caught it, because the terms belonging to segment 5
(`Dejourant`, `Leutezimmer`, `Badstube`, `Sonnabend`) were all absent. That is
precisely the failure the mechanical check exists for, and precisely the kind a
human skimming the Latvian would not notice.

## Flash against a human translation

Compared with the hand translation in `data/07_translation/lv_raw/p0054.md`:

| Segment | Hand | Flash |
| --- | --- | --- |
| 3 | Svētdienās abi kungi parasti jau agri devās… | identical |
| 5 | …kļuva ļoti klusu | …kļuva ļoti kluss |
| 6 | Kalpones nevarēja aiziet… | identical |
| 9 | …vienmēr lasīja sprediķi | …vienmēr nolasīja sprediķi |

Two differences in four segments, both defensible and both minor: `klusu` is
the more idiomatic adverbial, and `lasīja` suits a habitual action better than
the perfective `nolasīja`. This is a fluency-pass distinction, not an accuracy
one.

Flash failed one segment of ten by echoing the German back verbatim. It was the
segment whose German is itself malformed, where the writer broke `Soldatenleben`
across two lines with no hyphen. Validation caught it and a retry now handles it.

## Round-trip divergence does not work

The back-translation check was set to flag above 25% divergence. It fired on all
ten segments, including the nine that were correct.

Measured over verified-good translations, a faithful German round trip diverges
**29% to 67%**, because German coming back picks different synonyms and
compounds. That range overlaps what a wrong translation scores, so no threshold
separates them. The check is now advisory: it reports the number and flags only
gross divergence.

The two checks that did catch real errors were the glossary and validation.
Those are the load-bearing ones.


## Vision: the same model wins

Five handwritten line crops from page 54, scored against the verified text.

| Line | deepseek-flash | deepseek-v4-flash-vision-exp |
| --- | --- | --- |
| 4 | 60.0% | 104.0% |
| 8 | 5.7% | 7.5% |
| 13 | 7.0% | 7.0% |
| 21 | **0.0%** | 2.2% |
| 29 | 36.4% | 27.3% |
| **Mean CER** | **21.8%** | 29.6% |

`deepseek-v4-pro` declines images outright.

Two things follow, and the second is more important than the first.

**22% character error is weak.** A fine-tuned Kraken should reach 1-2%. This
engine is a tiebreaker on disputed lines, never a primary reader, and the
numbers say to keep it that way.

**The errors are bimodal, not uniformly mediocre.** Usually within a few
percent; occasionally an entirely invented sentence. Line 4 came back as
plausible German prose sharing almost nothing with the ink. A hallucination
that gets an equal vote can swing a column to nonsense while looking confident,
so `transcribe.tiebreak_is_plausible` discards a remote reading that resembles
neither local engine. The floor, 0.58, sits in the measured gap between the
invention at 0.51 and the worst honest reading at 0.65.

## The wrong-paragraph failure, and its real cause

Pro returned a fluent, accurate translation of the wrong paragraph twice in ten.
Flash did it once. Both were pulling a paragraph out of the surrounding context
block and translating that instead of the target.

This turned out to be a prompt-structure flaw rather than a model flaw. Context
sat loose in the middle of the prompt, between the glossary and the exemplars,
where it reads as just more German. Fencing it explicitly and moving the target
to the very end fixed it: page 54 went from one flagged segment of ten to zero.

## Final state

With flash pinned, reasoning off, the context fenced and the duplicate
truncation bug removed from `ChatBackend.complete`:

| | Before | After |
| --- | --- | --- |
| Segments flagged | 10 of 10 | **0 of 10** |
| Wall clock | 52s | 41s |
| Terms dropped | 0 | 0 |
