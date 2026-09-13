# Photographing pages with a phone

```
./start --phone
```

It prints two addresses. Open the second one on the phone, add `/scan`, and
photograph pages. Each picture is on the machine and being cleaned before the
next one is taken. Nothing to name, nothing to transfer afterwards.

## The certificate warning is expected

A phone browser will not give a web page the camera unless the page arrived
over HTTPS, or from localhost. A phone reaching this server across the house is
neither, so `--phone` serves over HTTPS using a certificate the server makes
for itself the first time.

Self-signed means the phone will warn once, because nobody vouched for that
certificate but the machine that made it. Continue past it. The alternative is
buying a certificate for a server that only exists on your own network.

Without `--phone`, the scanning page still works. It hands over to the phone's
own camera app instead, which always works and loses the framing grid.

## The screen

A frame with corner marks and thirds lines. **Fill the frame with one page.**
What is inside the frame is what gets kept: the photograph is cut to the guide,
so what you framed is what the machine reads, rather than whatever the sensor
saw around it.

The number at the top is the page about to be taken. It carries on from the
highest page already in the book, so you can stop, come back tomorrow, and not
leave a hole. Change the book with the selector.

The screen is kept awake while the page is open. A phone that sleeps between
pages has to be woken and re-aimed for every single one.

If a picture fails to send, its number is given back so the next press reuses
it rather than skipping.

## What still applies

Everything in docs/capture-guide.md about lighting and the matte black card
still holds, and matters more from a phone than from a tripod. Without a dark
background behind the page, the geometry layer will not straighten a crooked
shot and says so; see docs/image-correction.md.

A phone held in one hand over a book is exactly the photograph the correction
layer refuses to guess at. Lay the book flat, put the card under the page, and
hold the phone level.

## Watching it happen

On the computer, **Watch it work** on the Pages screen, or `#/b/<book>/queue`.
See docs/live-view.md.
