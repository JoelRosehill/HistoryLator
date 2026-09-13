# Tracing the lines

The crops of page 54 held two lines each: complete text at the left margin and
the next line's text at the right. Every stage downstream inherited that. The
engines read two lines as one, adjudication settled disagreements between
readings of different sentences, and the reviewer was shown a picture that did
not match the text under it.

## It was never skew

The obvious explanation is wrong, and the measurement says so immediately.
Shearing the page and asking which angle makes the row-ink profile sharpest
gives **0.00 degrees over the whole page**. Deskew is already optimal. There is
no rotation left to apply.

Measured in horizontal zones instead:

| Zone, top to bottom | Text slope |
| --- | --- |
| 1 | +3.0° |
| 2 | +3.3° |
| 3 | +3.2° |
| 4 | +1.4° |
| 5 | +0.9° |
| 6 | −0.1° |
| 7 | −0.9° |
| 8 | −1.2° |
| 9 | −1.7° |

Five degrees of swing from top to bottom. The hand drifts as it goes down the
page and a bound book does not lie flat. At +3 degrees a line falls 74 pixels
across the 1409-pixel page while being 48 pixels tall, so a horizontal band
that starts in the gap above one line finishes well inside the next.

**No single angle can fix a slope that changes down the page**, which is why
deskew, working correctly, left this untouched.

## The estimator had to be fixed first

The first version of the zone measurement returned the edge of its search range
for every zone, whatever range it was given. Shearing an image grows it, the new
rows are empty, and scoring the whole result rewards the steepest candidate for
padding the picture with blanks.

The fix is a fixed output height, tall enough for the steepest candidate, with
no trimming: every candidate is then scored on the same rows over the same total
ink. Trimming each candidate to its own valid window is the same bug in reverse,
since a steeper shear then discards more blank margin.

Validated against synthetic pages sheared by a known amount before being
trusted on a real one:

| True slope | Measured correction |
| --- | --- |
| −3° | +3.01° |
| −1° | +1.00° |
| 0° | +0.00° |
| +1° | −1.00° |
| +3° | −3.01° |
| +5° | −5.00° |

A level page reads 0.00° at any search width.

## Two corrections, in two places

**Restoration flattens the page.** A slope is fitted across the zones and each
row is sheared by its own amount, about the centre of the page so the
correction is split between the margins. Every column is translated, never
scaled, so letters keep the shape the writer gave them. Page 54 reports
`line-slope-spread=3.6 deg`.

That alone took the profile sharpness up 50% and the band heights from 29–61
pixels to 37–55. It was not enough on its own.

**Layout follows each line across the page.** Everything that kept failing
after flattening failed the same way, and it is worth stating plainly because
three different fixes were tried before the cause was clear.

A profile taken across the whole width assumes the lines are horizontal. What
it returns is a set of horizontal bands. A line that slopes leaves its band
partway across the page, so anything measured inside that band past that point
is measuring the neighbouring line. The writing position came out wrong on the
right-hand half of exactly the lines that slope most, and the boundary derived
from it then cut through the middle of the words there.

Profiles are taken in **sixteen narrow vertical strips** instead. Across ninety
pixels even a three-degree line moves five, so within one strip the lines
really are horizontal and the profile really does find them. Each line is then
followed from strip to strip: the peaks in the strip that sees the most lines
seed one track each, and every track is extended outwards, predicting from the
slope it has been running at and taking the nearest peak within half a pitch.

Three details make that robust.

- **Only real observations are stored.** A strip where a line has no ink
  contributes nothing, and the gap is filled by interpolating between the
  observations either side. Past the end of a short line there is nothing to
  interpolate between, so the curve holds its last measured value instead of
  climbing across empty paper into the line above.
- **Predicted slope is taken from the last few strips**, not end to end, and
  clamped. A line that levels off halfway should not keep climbing at the angle
  it started with.
- **Two tracks that land on the same writing are merged, and tracks may not
  cross.** An extra track splits a line and both halves get read as whole ones;
  a crossing turns the region between two lines inside out and one crop comes
  out empty.

## Where to cut

Four boundary shapes were measured. Foreign ink is the share of ink in a crop
belonging to another line.

| Boundary | Result |
| --- | --- |
| The band as a rectangle | 9.3% foreign, merged whole pairs of lines |
| Writing row ± 0.5 pitch | 1.4% foreign, 97.7% of its own kept, cut the tops off capitals |
| Halfway to each neighbour | still carried a readable strip of the line below |
| The emptiest row between them | complete lines, nothing else in them |

Halfway between two writing rows sounds right and is not: the writing row is
the foot of the letter bodies, so the midpoint between two of them falls
wherever it falls, and here it landed inside the upper half of the next line's
letters.

The gap between two lines is wherever there is no ink, which is worth measuring
rather than assuming. It cuts 59% less ink than the midpoint.

One subtlety, and it was a real bug. Between two well-separated lines most of
the gap is blank, so dozens of rows tie at zero ink and `argmin` returns the
first of them. That put the boundary immediately under the line above and
shaved the bottoms off its letters. The boundary goes through the **middle of
the longest tied run**, where a person would draw it.

## Cutting the line out

Three things have to be right at once, and each was got wrong first.

**It has to be level.** Every column is shifted so the writing sits on one row.
Straightening against the boundary instead looks similar and is not: a boundary
wanders to wherever the gap is, so the writing keeps its slope inside the crop
and climbs off the top edge. That is exactly what the first attempt did.

**All of it has to be there.** The crop is as tall as the widest gap between
the boundaries anywhere along the line, so the ascenders of one word and the
descenders of another both fit wherever they fall. A fixed reach clipped the
tops off capitals; sizing to the boundary alone clipped whichever end of the
line rose.

**None of the neighbours may be in it.** Anything past the boundaries is filled
with paper, so a column where this line sits high does not show the line below
underneath it. The line's width is measured column by column between its own
boundaries, not over a rectangle, or a crop runs out to wherever the
neighbours' text happens to end.

Nothing is rotated or scaled anywhere in this: each column is translated and no
more, so letters reach the recognition engines and the reviewer with the shape
and proportions the writer gave them.

## Seam carving was tried and measured worse

The textbook answer for sloping handwriting is to carve a minimum-ink path
between the lines. It was built, and on a flattened page it severed **4.6 times
more ink than a straight cut**: free to wander within its window, the path finds
routes that are locally cheap and globally worse than the gap it was meant to
follow. It was removed rather than kept as an option.

## What holds now

Page 54, 35 lines, matching the hand transcription exactly:

| | |
| --- | --- |
| Lines found | 35 of 35 |
| Segmentation warnings | none |
| Ink of a line cut off by its own crop | 0.00% |
| Neighbouring line visible in a crop | none |

Crops tile the page: line N stops exactly where line N+1 starts, so no stroke
is read twice or read by nothing. An earlier version capped how far a crop
could reach and dropped 312 pixels of ink into the strip at a paragraph break.

The reviewer sees the file the engines read, not a box cut from the page, so
the picture and the text under it cannot disagree about which words are on the
line.

A double-height step between lines is a paragraph break or a missed line, and
those are identical in the spacing. What separates them is whether there is
writing in the gap, so that is what gets checked. Page 54 has one 104-pixel
step at the break before "Sonntags fuhren", and flagging it would have taught
the operator to ignore the warning.
