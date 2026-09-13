# Putting the photograph square

Everything downstream assumes the page is flat, upright and rectangular. Line
tracing assumes it, the recognition engines assume it, and the reviewer sees
the result. A frame that is rotated, tilted or shot from an angle breaks all of
them at once, and it breaks them quietly: the pipeline still produces 35 lines
of confident German, they are simply the wrong words.

This layer runs first, before anything measures ink. `src/historylator/correct.py`.

## Three faults, in the order that makes each next one measurable

**Which way up.** A page shot sideways or upside down. Nothing else can be
measured until this is right, because every later test assumes the writing runs
left to right.

**Perspective.** A camera that is not exactly above the page centre turns a
rectangle into a trapezoid. No rotation fixes that: the top of the page ends up
a different size from the bottom, so one angle cannot straighten both. The page
is found as a four-cornered shape and warped back to a rectangle.

**Rotation.** Whatever is left, which is small, handled by the existing deskew.

## What it recovers

Page 54 photographed on a matte black card, then broken in known ways. Corner
error is how far the detected corners sit from the true ones, on a frame about
2900 pixels tall. Lines is what the segmenter finds afterwards, against the 35
of the hand transcription.

| How it was shot | Corner error | Lines |
| --- | --- | --- |
| Square on | 8.3 px | 35 |
| Rotated 4° | 7.4 px | 35 |
| Rotated −7° | 7.5 px | 35 |
| Rotated 25° | 7.8 px | 35 |
| Camera off to one side | 7.7 px | 35 |
| Camera high and to the left | 6.6 px | 35 |
| Strong tilt and rotation | 8.2 px | 35 |

Every one comes back to exactly 35 lines with no segmentation warnings.

Orientation recovers exactly from all four quarter turns, pixel for pixel.

## When it refuses, and why that is the feature

The first version of the detector was confidently wrong on the one real
photograph in the project: a handheld shot across a dinner table with a plate,
a hand and the facing page in frame. It returned the whole frame as a
quadrilateral. The corner angles looked right, the area looked right, and the
page would have been warped along with everything else in the picture.

So a candidate outline now has to pass a test of whether it is a page edge at
all: how much brighter it is just inside the outline than just outside, as a
share of the page's own brightness.

| | Edge contrast |
| --- | --- |
| Page on a matte black card | 0.78 |
| The same page across a dinner table | 0.27 |
| Threshold | 0.45 |

Below the threshold the frame is passed through untouched with a warning
naming the two fixes: shoot it on a black card, or put the page's corners in
`data/00_raw/crops.yaml`.

This is deliberate. **A wrong quadrilateral warps the writing into nonsense,
which is far worse than not warping it at all**, and no cheap test rescues
corner detection in a cluttered scene. Refusing is the honest answer, and the
capture guide already asks for the conditions that make it unnecessary.

## Overrides

`data/00_raw/crops.yaml` is per page, as fractions of the frame, and always
wins. A person sees the page in a second where the detector cannot.

```yaml
p0054: [0.085, 0.03, 0.835, 0.89]                     # a box: x0 y0 x1 y1
p0055: [0.09, 0.04, 0.86, 0.03, 0.87, 0.91, 0.10, 0.92]   # four corners
```

Four numbers is a box, eight is four corners in the order top-left, top-right,
bottom-right, bottom-left. Use corners when the page is rotated or tilted in
the frame, because a box cannot describe either.

## Details worth knowing

**The warp never throws anything away.** The output is sized from the longer of
each pair of opposite edges, so the part of the page that was furthest from the
camera is scaled up to match the near part rather than the near part being
squeezed down.

**A page is only turned over when two independent cues agree.** One is that
prose is aligned down one side and ragged down the other, so the line starts
scatter less than the line ends; measured on page 54, 38 pixels against 56, and
67 against 39 when inverted. The other is that Latin script reaches further
above the writing than below it, because more letters carry ascenders than
descenders. When they disagree the page is left alone, because turning a page
that was already upright is the worst outcome available: every stage still
runs, still produces confident text, and the text is upside down.

**Keystone beyond 12° is reported.** It is corrected, but the far edge of the
page is being stretched and will be softer than the near edge, which is worth
knowing before blaming the recognition engines.
