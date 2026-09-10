# DeepSeek benchmark, page 54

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
