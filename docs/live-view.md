# Watching the machine work

The Pages screen has a **Watch it work** button. Every page being worked on,
shown at once, painted in as it is read.

## The layers overlap

Cleaning a photograph is processor work and reading it is graphics-card work.
Running them one after another leaves whichever one is idle doing nothing, so
each layer is its own set of workers with its own queue, and a page moves on
the moment its layer is done with it.

Page five is being cleaned while page four is being cut into lines and page
three is being read. Any one page still goes through the layers in order; they
simply never wait for each other across pages.

| Layer | Workers | Why |
| --- | --- | --- |
| Cleaning the photograph | 2 | Processor work, and two is where a four-core machine stops gaining |
| Cutting it into lines | 2 | The same |
| Reading the handwriting | 1 | The graphics card holds one model. A second worker would either load the weights twice, which does not fit, or queue behind the first anyway while making the memory arithmetic wrong |
| Settling disagreements | 2 | Processor work again, and cheap |

Measured on six pages through the offline profile: the layers were running two
or more at once in 23 of 56 samples.

## The wall

Eighteen tiles. Past that they are too small to tell anything from, and the
pages not shown are waiting their turn with nothing to see. They float into the
view as the ones on screen finish.

Order is deliberate: **pages being worked on come first**, the furthest along at
the front, so the screen is always full of things that are moving. A page that
has just finished keeps its place for twelve seconds, so the finished result,
the whole page coloured in, is actually seen before a waiting page takes its
slot.

Each tile shows:

- The picture, which changes from the photograph to the cleaned page once
  cleaning is done.
- Four dots, one per layer: grey ahead, amber now, green done.
- **The line boxes**, drawn as soon as the page is cut up, and **filled green as
  each line is read**. Reading is slower than everything else combined, so
  without this a page says "reading" for a minute with nothing to show and
  cannot be told from one that has hung.
- What it is doing, and the line count while it reads.

Clicking a tile opens that page for checking.

## Why geometry rather than pictures

The line boxes are sent to the browser as coordinates and drawn on a canvas,
not rendered into an image on the server. A line can then be coloured the
moment it is read without fetching a picture again, which across eighteen tiles
is the whole difference between a live view and a stuttering one.

Tiles are kept and updated rather than rebuilt on every poll, for the same
reason. The wall polls about twice a second while there is work and every two
and a half seconds when there is not.

## When something fails

One unreadable photograph out of 250 is normal and is fixable later. It turns
red on the wall with the reason, and the other 249 carry on.
