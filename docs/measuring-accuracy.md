# Measuring accuracy, and the pages held back to do it

## The problem

Every page corrected in the editor is written twice. The verified German goes
to `data/05_verified/` for reading. The same corrections go to `groundtruth/`
as training pairs, which is what Stage 6 fine-tunes the recogniser on. That is
the loop that makes it better at this particular hand.

It also destroys the ability to measure it. Scoring the machine on a page it
was trained on measures how well it memorised your corrections, and the number
that comes out reads exactly like accuracy. It is grading a student on the
questions you gave them the answer sheet for.

## What is held back

Five pages, spread through the book. They are corrected like any other page,
because without the correct text there is nothing to score against. They never
enter `groundtruth/`, so training never sees them, so the error rate reported
for them is a real statement about the book.

`make evaluate` scores those pages and only those pages. It refuses to score a
page it finds in `groundtruth/` and says why, rather than printing a flattering
number.

## Nobody has to choose them

They are picked automatically, the first time about twenty pages have been
photographed, spread evenly through whatever has been shot. The choice is
written to `holdout.json` beside the book's data and never revisited: a holdout
that follows the page count measures nothing across time, which is why config
asks for names rather than a count.

Spread rather than random because a hand changes over a long memoir. The pen
runs dry, the writing tightens, the writer ages. Five pages clustered at the
front would measure only how he wrote in the first chapter.

To pick them yourself instead, name them in `config/project.yaml`:

```yaml
train:
  holdout: [p0026, p0076, p0126, p0176, p0226]
```

Config always wins, and nothing is written when it is set.

## The guard

`ingest` refuses to write training pairs for a held-out page. The verified text
is written as normal and the run says so:

```
held out (spread through 214 photographed page(s)): p0022, p0065, p0108, p0150, p0193
    ! p0065 is a held-out page: verified text written, no training pairs.
```

This is enforced at the one place training pairs are written, because the
failure is silent and irreversible. Once a page is in `groundtruth/` it can
never honestly be scored again, and nothing about the run would have looked
wrong at the time.

## Until then

With fewer than twenty pages photographed the holdout is empty and
`make evaluate` says so rather than scoring something meaningless. That is the
honest answer to "what is the error rate" before there is a book to measure:
there isn't one yet.
