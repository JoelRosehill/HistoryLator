# Capture guide

Print this and keep it beside the book. Getting capture right is worth more
than every model choice downstream combined, and it is the one stage that
cannot be redone later without the book in front of you again.

## Before the first page

- [ ] Camera on a tripod or copy stand, lens pointing straight down at the
      page centre. Not handheld, and not at an angle.
- [ ] Two lamps at roughly 45 degrees, one either side, same bulb type in both.
      No flash. No overhead light casting your own shadow across the page.
- [ ] Matte black card covering the facing page and any ribbon or bookmark.
- [ ] Sheet of non-glare glass over the page, or weights on the outer margin.
      Nothing that puts fingers in frame.
- [ ] Aperture f/5.6 to f/8. Lowest ISO that still gives a fast enough shutter.
- [ ] Two-second timer or a remote release, so pressing the button does not
      shake the camera.
- [ ] Manual focus, locked. Autofocus will hunt between the glass and the paper.
- [ ] White balance set once, manually, and not changed again.

## Framing

The page should fill the frame with a small margin of background on all four
sides. Long edge of the image at least 2400 pixels across the page, and 3500 or
more if the camera allows. That is roughly 300 dpi, which is what the line
segmenter needs to find ascenders and descenders reliably.

One page per photograph. Never two pages in one shot.

## Reference shot

Once per session, before you start, photograph a grey card and a ruler in the
same position as the page. If the lighting drifts later, that shot is what
makes it correctable.

## Naming

`p0054.jpg`, zero-padded to four digits, matching the number printed on the
page. If a page carries no number, continue the sequence and note it.

For a page photographed twice, keep both: `p0054.jpg` and `p0054_alt.jpg`. The
pipeline can be pointed at whichever is better.

## Shoot ten pages first

Do ten pages, stop, and run them through the pipeline before doing the rest.
Ten pages is enough to expose a systematic problem in framing, focus or
lighting. Discovering that problem after 250 pages means shooting all of them
again.

Run:

```
make restore
```

Then look at the output in `data/01_normalized/`. The writing should be dark
and crisp on a clean pale background, the red ruling should have largely
vanished, and no part of any line should be cut off at an edge.

## Things that go wrong

**Ruling still strongly visible after restoration.** The red-channel trick
depends on the ruling being red and the ink being blue-black. If a section of
the book is written in a different ink, set `restore.channel: auto` in
`config/project.yaml` and it will pick the best channel per page.

**Lines clipped at the right edge.** The crop is too tight. Widen the entry in
`data/00_raw/crops.yaml`, or reframe with more margin.

**"page not located" warning.** Automatic page detection failed, usually
because something else in frame is as textured as the page. Mask the background
better, or add a manual box to `data/00_raw/crops.yaml`.

**"no page edge was found" warning.** The page did not stand out from what is
behind it, so nothing was straightened. This is what the matte black card is
for. Without it, rotation and camera angle go uncorrected, and on a cluttered
background the detector would otherwise warp the plate and your hand along with
the page. Re-shoot on the card, or put that page's corners in
`data/00_raw/crops.yaml`. See docs/image-correction.md.

**"low ink contrast" warning.** Underexposed or lit too flatly. Re-shoot that
page rather than trying to rescue it in software.

**Text curving away into the gutter.** Press the page flatter. A line that
curves more than about one line-height across the page width will not segment
cleanly.
