# The web interface

```
make serve
```

Then open `http://localhost:8765`. Python's standard library only: no
framework, no build step, no `node_modules`, no database. A family member
should be able to run one command years from now and have it still work.

## What it is for

Three screens, in the order the work happens.

**Your books.** One book is one handwritten volume. Start it with a name.

**Pages.** Add photographs, press *Scan every page*, and watch it work. Each
page shows a thumbnail and one word saying what it needs next: *not scanned*,
*ready to check*, *German to check*, *to translate*, *finished*. Scanning runs
on a background thread, so closing the window does not stop it, and every stage
writes to disk and skips what it has already done, so stopping and resuming
tomorrow costs nothing.

**One page.** Two tabs: check the German, then compare it with the Latvian.

## Nothing typed is ever lost

This is the promise the whole design is built around, and it has three layers
because each one fails differently.

| Layer | Survives | Speed |
| --- | --- | --- |
| `localStorage`, on every keystroke | the tab closing, a crash | instant |
| The server, 600ms after you stop typing | anything, including the browser | fast |
| `sendBeacon`, when the tab is hidden or closed | the gap between the two | last resort |

Reopening a page applies any local draft the server never received and pushes
it up immediately. The indicator in the corner always says which state you are
in, including **Kept on this computer** when the server cannot be reached,
which is a real state and not an error: keep typing, it retries.

On disk, every save is written to a temporary file and renamed over the old
one. A save interrupted half-way leaves the previous version intact rather than
a truncated file, which would lose the page silently.

## How the editing works, and why

Both editors are ordinary `<textarea>` elements. That is a deliberate decision,
not a shortcut. Undo, redo, select, spellcheck, accented keyboards, phone
keyboards and screen readers all work because the browser is doing them. Custom
word-by-word editors look cleverer in a screenshot and break every one of
those, and this text will be corrected by a relative on whatever machine they
own.

What is layered on top is the part a plain text box cannot do.

**The line picture sits directly above the box you type in.** The eye never
travels between a page image somewhere else on screen and the text being
corrected. This is the layout every serious transcription tool converged on.

It shows the file the recognition engines read, not a box cut from the page, so
the picture and the text under it cannot disagree about which words are even on
the line. Those crops follow the writing rather than assuming it is level; see
docs/line-tracing.md for why that was necessary and what it measured.

**Disagreements become one-click alternatives.** Adjudication already recorded,
for every word, what each engine read and why one won. Those words get an
orange chip: `mußte instead of musste`, hovering shows which engine said which.
Clicking swaps it into the line. Correcting the hard words is picking from a
short list rather than squinting at handwriting and retyping; everything
without a chip was unanimous and is very likely right.

Chips swap by matching the word, not its position, because you may have already
retyped the line. A chip whose word is no longer there greys out instead of
corrupting the line.

A chip offering a reading that would **modernise the writer's own spelling**
says so on its face: `mußte instead of musste — modern spelling; this writer
wrote musste`. Page 54 has eight of them, `WachtMeister` and `KaffeKanne`
among them. The reviewer still decides, and is never blocked, but the
adjudicator refused that reading on purpose and a chip that stays silent about
it turns the orthography guard into something one tired click undoes.

**Side by side is one paragraph per row**, German left, Latvian right, both on
the same line of the screen. Checking is reading across rather than hunting.
Paragraphs the three-stage loop flagged carry the reason next to them, and
approved ones say *Both checks passed*.

| Key | Does |
| --- | --- |
| Ctrl + Enter | Mark this line correct and jump to the next |
| Escape | Put back what the machine read |
| Tab | Next line |
| Alt + ← / → | Previous / next page |

## Running on an old laptop

The interface is one HTML file, one CSS file and one JavaScript file, about
40 KB together, plus Anime.js at 17 KB served from this machine.

- The page list never loads full photographs. Thumbnails are generated once at
  240px and cached beside the data.
- Cards are appended sixty at a time, so a 250-page book shows its first row
  immediately instead of building 250 cards first.
- Images load only when they scroll into view, and line crops are cut on demand
  rather than written as 8,750 small files.
- No shadows, blurs or gradients on anything that scrolls. Those are what make
  a long list stutter on old hardware.
- Animation is Anime.js on the progress bar, the toast and the first paint of a
  list, and it turns itself off entirely under `prefers-reduced-motion`.

## Who can reach it

Bound to `127.0.0.1` by default, which means this machine only.

```
make serve HOST=0.0.0.0        # the rest of your network can reach it
```

There is no password. Anyone who can reach the address can read and change the
book, and the machine it runs on holds the photographs and an API key. It
prints that warning when you start it that way. Do not forward the port to the
internet.

The page itself is locked down: a content security policy of `default-src
'self'` means nothing on it can load or send anything to another host, so the
manuscript cannot leave by way of the browser.

Two things the browser is never allowed to do, both enforced on the server:

- **Walk the disk.** Page names must match `[A-Za-z0-9_-]`, book names are
  folded to a safe folder name, and static paths are resolved and checked
  against the `web/` directory.
- **Overwrite the evidence.** A save applies text and done-flags and nothing
  else. A stale tab cannot rewrite what the engines read or the per-word
  disagreements a reviewer is working from.

## Where the work lives

```
projects/<book>/
    project.yaml         this book's settings
    data/00_raw/         the photographs, irreplaceable
    data/01_normalized/ … 07_translation/    derived, rebuildable
    edits/<page>.json    what the human typed
```

Everything under `data/` can be regenerated from the photographs. `edits/`
cannot be regenerated from anything, so it is the directory to back up.

Re-running the pipeline over a page somebody has already corrected does not
touch their text. The new machine reading arrives beside it as `machine`, the
line is marked `changed`, and the human decides. Silently replacing a corrected
page with a fresh guess is the one unrecoverable mistake this program could
make, so it cannot.
