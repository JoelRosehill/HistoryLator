# The three-stage loop

Stage 8 no longer trusts a translation because a model produced it. Two judges
try to break every paragraph, and it is only accepted when both fail to.

```
stage 1  translate   German -> raw Latvian
stage 2  grammar     every word, every number, no surrounding text
stage 3  context     the whole paragraph plus its neighbours
```

A paragraph that either judge rejects goes back to stage 1 with the findings
attached, up to three rounds. Anything still unresolved reaches the human
reviewer with the argument recorded rather than being quietly accepted.

Run it with `make translate`. `--no-verify` skips the loop and drafts only.

## Why two judges and not one better prompt

The two look at deliberately different windows, and each is blind where the
other sees. Stage 2 gets a short chunk with no surrounding text, because that
is the only way to notice a dropped clause: given the wider story a reader
fills the gap in without seeing it. Stage 3 gets the neighbours, because a
sentence can be word-perfect and still put the wrong person on the horse.

Measured on page 54: twelve sabotaged paragraphs and five untouched controls,
each judged three times, 48 judgements per column. "Catch" counts a sabotage
correctly rejected; "pass" counts correct text correctly approved.

| Sabotage | Stage 2 | Stage 3 | Loop |
| --- | --- | --- | --- |
| Distance changed, 20 versts to 50 | 3/3 | 3/3 | 3/3 |
| Father becomes mother | 3/3 | 3/3 | 3/3 |
| Negation dropped | 3/3 | 3/3 | 3/3 |
| Opening sentence deleted | 3/3 | 3/3 | 3/3 |
| A sentence invented | 2/3 | 3/3 | 3/3 |
| Pronoun resolved to the wrong group | 0/3 | 2/3 | 2/3 |
| Latvian case ending wrong | 3/3 | 0/3 | 3/3 |
| Adjective flipped, older to young | 3/3 | 3/3 | 3/3 |
| Subordinate clause dropped mid-paragraph | 3/3 | 0/3 | 3/3 |
| A hedge turned into a certainty | 3/3 | 1/3 | 3/3 |
| **Correct text, 5 controls** | **15/15** | **15/15** | **15/15** |
| **Total** | **44/48** | **39/48** | **47/48** |

Neither judge is good enough alone, and their failures barely overlap. Stage 3
never once caught a wrong case ending or a dropped subordinate clause; stage 2
never once caught the mis-resolved pronoun, and cannot, because the antecedent
is in a paragraph it is not shown.

No control was ever rejected, including one deliberately rewritten to read more
smoothly. That matters more than the catch rate: a judge that rejects good text
costs rounds, then hands the reviewer a queue of paragraphs with nothing wrong.

## Making a judge look

Both judges were caught approving an error they had the evidence for, and both
were fixed the same way: made to copy the German out and write the Latvian
beside it, in a table, before reaching a verdict.

Stage 3 read `In der Zeit ihrer Abwesenheit` beside a Latvian rendering that
named the farmhands, where the previous paragraph makes it plainly the two
gentlemen, and approved. Stage 2 read `20 Werst` beside `piecdesmit verstis`,
fifty versts, and approved, three times out of three.

Neither was unable to make the comparison. Nothing made either look. The tables
are the fix, and they cost one field in a JSON reply:

```json
{"who":   [{"de": "ihrer", "refers_to": "die beiden Herrn",
            "lv": "Kalpu", "agrees": false}]}
{"facts": [{"de": "20 Werst", "lv": "piecdesmit verstis", "same": false}]}
```

Both went from missing the error every time to catching it every time. A row
marked `false` blocks the paragraph even if the judge then forgets to file it
as an issue, because the table is its own working. The tables are kept in the
report: one line per pronoun saying who the German meant and who the Latvian
named is the most readable evidence the reviewer gets.

## What a judge is not allowed to do

**Overrule a mechanical check.** The glossary, the `[?]` markers and the length
and language checks are facts, not opinions, and are not put to a vote. A
paragraph failing one is rejected whatever the judges say, and the judges are
not called on it at all: two model calls to be told a paragraph is fine, when
the glossary has already proved it is not, teach the loop nothing.

**Invent work.** Every finding must quote the German it concerns, and a finding
quoting German that is not in the paragraph is discarded unread. Models asked
to find fault find fault; this costs nothing and removes most of it. A judge
that rejects a paragraph and substantiates none of it does not force a round,
because there would be nothing for the redo to fix. The objection is still
recorded for the human.

**Ask for better prose.** This is the raw pass. It is flat on purpose, so a
family member can lay it beside the German phrase by phrase, and smoothing
happens later over verified text. Both prompts say so at length. Without that
sentence the judges treat every literal rendering as a defect and three rounds
of redo destroy exactly the property the pass exists to have.

**Be silent and have it count as approval.** An unparseable reply, a timeout or
a rate limit is a blocking issue, not a pass. Nothing was checked.

## Termination

Three failure modes, all bounded, none of which end in a silent accept.

**Out of rounds.** The best round is kept, not the last: a late redo can be
worse than what it replaced. Best means fewest mechanical problems first,
because those are facts, then fewest blocking issues.

**Oscillation.** Stage 2 asks for one word, stage 3 asks for another, and the
translation flips between them. A redo returning a text already rejected ends
the loop at the point the disagreement became visible rather than three rounds
later.

**A redo that produces nothing.** The previous text is kept and flagged.

Every one of these hands the paragraph to the human with the full argument in
`lv_raw.json`: each round's text, each judge's verdict and table, and what was
still outstanding. A paragraph the loop approved and one it gave up on look
identical in `lv_raw.md` apart from a tag, so the difference lives in the
record.

The redo always carries the rejected text and the specific findings. Without
them it is the draft call again, and at temperature zero it returns the same
text: the loop would spend its whole budget converging on nothing.

## Cost

Page 54, ten paragraphs, DeepSeek flash with reasoning off, the whole loop:

| | |
| --- | --- |
| Wall clock | 43s |
| Paragraphs settled in round 1 | 9 of 10 |
| Paragraphs needing a redo | 1 |
| Paragraphs reaching the human | 0 |

The one redo was real. Round 1 produced `mazais kafijas kanniņa`, a masculine
adjective on a feminine noun. Stage 2 named the agreement error, round 2
returned `mazā kafijas kanniņa`, and both judges approved it. The five-pass
pipeline that ran before this loop shipped that paragraph as clean.
