# Photographing pages with a phone

```
./start
```

It prints two addresses. Open the second one on the phone and photograph
pages. Each picture is on the machine and being cleaned before the next one is
taken. Nothing to name, nothing to transfer afterwards.

## Why there are two addresses

They are two doors into one running program, and they share everything: one
queue, one set of books, one pipeline. A page shot on the phone shows up on the
computer while it is still being cleaned.

The computer gets plain HTTP, because the browser is on the same machine and a
certificate there would only add a warning to click through.

The phone gets HTTPS, because it has no choice. **A phone browser will not give
a web page the camera unless the page arrived over HTTPS**, or came from
localhost, and a phone reaching this machine across the house is neither.

## The certificate warning is expected

The certificate is made by this machine, for this machine, the first time it
starts. Nobody else vouched for it, so the phone warns once. Continue past it.
The alternative is buying a certificate for a server that only exists on your
own network.

It is remade if the machine's address changes, which home networks do by lease.
A certificate that no longer names the current address still works, but the
warning it shows is worse and easy to mistake for something being wrong.

If the certificate cannot be made at all, the scanning page still works: it
hands over to the phone's own camera app, which always works and loses the
framing grid.

## Keeping it off the network

```
./start --local
```

Nothing but this computer can reach it. Phones included, so scanning stops
working.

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
