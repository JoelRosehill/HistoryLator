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

That alone took the profile sharpness up 50%, the band count from 37 to exactly
the 35 lines of the hand transcription, and the band heights from 29–61 pixels
to 37–55.

**Layout follows what is left.** Each line still wanders on its own, by a median
of 9 pixels and up to 38 against a 42-pixel line height, so the crop boundaries
are curves rather than straight edges.

## Where to cut

Four shapes were measured. Foreign ink is the share of ink in a crop belonging
to another line.

| Crop shape | Result |
| --- | --- |
| The band as a rectangle | 9.3% foreign, merged whole pairs of lines |
| Writing row ± 0.5 pitch | 1.4% foreign, 97.7% of its own kept, cut the tops off capitals |
| Halfway to each neighbour | still carried a readable strip of the line below |
| Along the emptiest row between them | complete lines, a sliver of an ascender left |

A band is the wrong shape: it runs from the topmost ascender to the lowest
descender, which on handwriting this tight is most of the way to the next line.

A fixed reach is the wrong size: it is the same for a line of capitals and a
line of descenders, so whichever it is sized for it clips the other.

Halfway between two writing rows sounds right and is not. The writing row is the
foot of the letter bodies, so the midpoint between two of them falls wherever it
falls, and here it landed inside the upper half of the next line's letters.

**The gap between two lines is wherever there is no ink, and that is worth
measuring rather than assuming.** Searching for the emptiest row per column
slice cuts 59% less ink than the midpoint.

Some ink always has to be cut. In a hand this tight one line's descenders and
the next line's ascenders occupy the same rows, and no boundary of any shape
separates them completely.

## Seam carving was tried and measured worse

The textbook answer for sloping handwriting is to carve a minimum-ink path
between the lines. It was built, and on a flattened page it severed **4.6 times
more ink than a straight cut**: free to wander within its window, the path finds
routes that are locally cheap and globally worse than the gap it was meant to
follow. It was removed rather than kept as an option.

## What holds now

- 35 lines, matching the hand transcription exactly, with no warnings.
- Crops tile the page: line N stops exactly where line N+1 starts, so no stroke
  is read twice or read by nothing. An earlier version capped how far a crop
  could reach and dropped 312 pixels of ink into the strip at a paragraph break.
- The reviewer sees the file the engines read, not a box cut from the page, so
  the picture and the text under it cannot disagree about which words are on
  the line.

A double-height step between lines is a paragraph break or a missed line, and
those are identical in the spacing. What separates them is whether there is
writing in the gap, so that is what gets checked. Page 54 has one 104-pixel step
at the break before "Sonntags fuhren", and flagging it would have taught the
operator to ignore the warning.
