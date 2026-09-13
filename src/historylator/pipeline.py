"""Every layer working at once, each on whatever the layer before it finished.

Photographs arrive one at a time from a phone, so the pipeline cannot be a
batch that starts when the last page is in. It also should not be a queue that
runs one page through all four layers before touching the next: cleaning a
photograph is processor work, reading it is graphics-card work, and doing them
one after another leaves whichever one is idle doing nothing.

So each layer is its own set of workers with its own queue, and a page moves to
the next queue the moment its layer is done with it. Page five is being cleaned
while page four is being cut into lines and page three is being read. The
layers still happen in order for any one page; they simply never wait for each
other across pages.

How many workers each layer gets is not arbitrary.

    clean    2   processor work, and two is where a four-core machine stops
                 gaining
    cut      2   the same
    read     1   the graphics card holds one model. A second worker would
                 either load the weights twice, which does not fit, or queue
                 behind the first anyway while making the memory maths wrong
    settle   2   processor work again, and cheap

Progress is reported per page and per line, because reading is slower than
everything else combined and a page that says "reading" for a minute with
nothing to show is indistinguishable from one that has hung.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from .projects import Project

log = logging.getLogger(__name__)

#: The layers, in order, with what to call them and how many run at once.
LAYERS: list[tuple[str, str, int]] = [
    ("clean", "Cleaning the photograph", 2),
    ("cut", "Cutting it into lines", 2),
    ("read", "Reading the handwriting", 1),
    ("settle", "Settling disagreements", 2),
]
LAYER_NAMES = [name for name, _, _ in LAYERS]

#: How long a finished page stays on the wall before a waiting one takes its
#: place. Without it a page vanishes the instant it is done and the finished
#: result, the whole page coloured in, is never actually seen.
LINGER_SECONDS = 12.0
LAYER_LABELS = {name: label for name, label, _ in LAYERS}


@dataclass
class PageProgress:
    """Where one page has got to. Read by the browser, written by a worker."""

    page: str
    layer: str = "waiting"
    done_layers: list[str] = field(default_factory=list)
    lines: int = 0
    lines_read: int = 0
    engine: str = ""
    queued_at: float = 0.0
    started_at: float = 0.0
    finished_at: float = 0.0
    error: str = ""
    notes: list[str] = field(default_factory=list)
    #: Which line indices have been read so far. The cache on disk is only
    #: written when a whole engine finishes, so without this a page shows
    #: nothing for a minute and then everything at once.
    read_indices: list[int] = field(default_factory=list)
    #: Bumped whenever the picture a watcher should show has changed, so the
    #: browser knows to fetch it again rather than polling the image itself.
    frame: int = 0

    @property
    def finished(self) -> bool:
        return self.layer in ("done", "failed")

    @property
    def position(self) -> float:
        """How far through, 0 to 1. Used to order the wall, most advanced first."""
        if self.layer == "done":
            return 1.0
        if self.layer == "failed":
            return 1.0
        share = len(self.done_layers) / len(LAYERS)
        if self.layer == "read" and self.lines:
            share += (self.lines_read / self.lines) / len(LAYERS)
        return min(share, 0.999)

    def as_dict(self) -> dict:
        return {
            "page": self.page, "layer": self.layer,
            "label": LAYER_LABELS.get(self.layer, self.layer.title()),
            "done_layers": list(self.done_layers),
            "lines": self.lines, "lines_read": self.lines_read,
            "engine": self.engine, "error": self.error,
            "notes": self.notes[-3:], "frame": self.frame,
            "position": round(self.position, 3),
            "waited": round((self.started_at or time.time()) - self.queued_at, 1)
            if self.queued_at else 0.0,
            "elapsed": round((self.finished_at or time.time()) - self.started_at, 1)
            if self.started_at else 0.0,
        }


class Pipeline:
    """One per book. Holds the queues, the workers and everyone's progress."""

    def __init__(self, project: Project) -> None:
        self.project = project
        self.progress: dict[str, PageProgress] = {}
        self.version = 0            # bumps on every change, so a watcher can poll cheaply
        self._lock = threading.Lock()
        self._queues = {name: queue.Queue() for name, _, _ in LAYERS}
        self._workers: list[threading.Thread] = []
        self._stop = threading.Event()
        self._started = False

    # --- outside world -----------------------------------------------------

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        for name, _, count in LAYERS:
            for n in range(count):
                thread = threading.Thread(
                    target=self._work, args=(name,),
                    name=f"{self.project.slug}-{name}-{n}", daemon=True)
                thread.start()
                self._workers.append(thread)

    def submit(self, page: str, force: bool = False) -> None:
        """Put one page in at the top. Safe to call while everything runs."""
        with self._lock:
            existing = self.progress.get(page)
            if existing and not existing.finished and existing.layer != "waiting":
                return          # already moving through; do not queue it twice
            self.progress[page] = PageProgress(page=page, queued_at=time.time())
            self.version += 1
        self.start()
        self._queues["clean"].put((page, force))

    def submit_all(self, force: bool = False) -> int:
        pages = self.project.page_names()
        for page in pages:
            self.submit(page, force)
        return len(pages)

    def stop(self) -> None:
        self._stop.set()

    def snapshot(self, limit: int = 18) -> dict:
        """What the wall should show, in the order it should show it.

        Pages being worked on come first, the furthest along at the front, so
        the screen is always full of things that are moving. Finished pages
        fill whatever room is left, newest first, and are pushed off as new
        work arrives: the point of the wall is watching the work, and a page
        that is done has nothing left to watch.

        Pages past the limit are not sent at all. They are waiting their turn
        with nothing to see, and they float into the view as the ones on
        screen finish.
        """
        now = time.time()

        def rank(progress: PageProgress) -> tuple:
            # A page that has just finished is still worth looking at, so it
            # keeps its place at the front for a few seconds before a waiting
            # one floats in.
            fresh = (progress.finished
                     and now - progress.finished_at < LINGER_SECONDS)
            settled = progress.finished and not fresh
            return (settled, -progress.position,
                    -progress.finished_at if progress.finished else progress.queued_at)

        with self._lock:
            rows = sorted(self.progress.values(), key=rank)
            version = self.version
            working = sum(1 for p in rows if not p.finished)
            done = sum(1 for p in rows if p.layer == "done")
            failed = sum(1 for p in rows if p.layer == "failed")

        return {
            "version": version,
            "showing": [p.as_dict() for p in rows[:limit]],
            "waiting": max(len(rows) - limit, 0),
            "total": len(rows), "working": working,
            "done": done, "failed": failed,
            "layers": [{"name": n, "label": l} for n, l, _ in LAYERS],
        }

    # --- workers -----------------------------------------------------------

    def _update(self, page: str, **fields) -> None:
        with self._lock:
            progress = self.progress.get(page)
            if progress is None:
                return
            for key, value in fields.items():
                setattr(progress, key, value)
            self.version += 1

    def _note(self, page: str, message: str) -> None:
        with self._lock:
            progress = self.progress.get(page)
            if progress is not None:
                progress.notes.append(message)
                del progress.notes[:-6]
                self.version += 1

    def _advance(self, page: str, layer: str) -> None:
        """Mark a layer finished for this page and hand it to the next one."""
        with self._lock:
            progress = self.progress.get(page)
            if progress is None:
                return
            if layer not in progress.done_layers:
                progress.done_layers.append(layer)
            progress.frame += 1
            self.version += 1

        index = LAYER_NAMES.index(layer)
        if index + 1 < len(LAYER_NAMES):
            self._queues[LAYER_NAMES[index + 1]].put((page, False))
        else:
            self._update(page, layer="done", finished_at=time.time())

    def _work(self, layer: str) -> None:
        handler = getattr(self, f"_{layer}")
        while not self._stop.is_set():
            try:
                page, force = self._queues[layer].get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                with self._lock:
                    progress = self.progress.get(page)
                    if progress is not None:
                        progress.layer = layer
                        if not progress.started_at:
                            progress.started_at = time.time()
                        self.version += 1
                handler(page, force)
                self._advance(page, layer)
            except Exception as exc:
                # One bad photograph out of 250 is normal and is the operator's
                # to fix. Taking the other 249 down with it is not.
                log.warning("%s failed on %s\n%s", layer, page, traceback.format_exc())
                self._update(page, layer="failed",
                             error=f"{LAYER_LABELS[layer]}: {type(exc).__name__}: {exc}",
                             finished_at=time.time())
            finally:
                self._queues[layer].task_done()

    # --- the layers themselves ---------------------------------------------

    def _clean(self, page: str, force: bool) -> None:
        import cv2

        from .restore import restore_page

        target = self.project.stage("restored") / f"{page}.png"
        if target.exists() and not force:
            return
        source = self.project.raw_image(page)
        if source is None:
            raise FileNotFoundError("no photograph for this page")

        image, report = restore_page(source, self.project.config().get("restore", {}))
        target.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target), image)
        for warning in report.warnings:
            self._note(page, warning)

    def _cut(self, page: str, force: bool) -> None:
        from .layout import layout_page, write_lines

        manifest = self.project.stage("layout") / page / "lines.json"
        if not manifest.exists() or force:
            restored = self.project.stage("restored") / f"{page}.png"
            image, report = layout_page(restored, self.project.config().get("layout", {}))
            write_lines(image, report, self.project.stage("layout"))
            for warning in report.warnings:
                self._note(page, warning)

        import json
        count = len(json.loads(manifest.read_text(encoding="utf-8"))["lines"])
        self._update(page, lines=count, lines_read=0)

    def _read(self, page: str, force: bool) -> None:
        from .transcribe import transcribe_page

        htr = self.project.config().get("htr", {})
        manifest = self.project.stage("layout") / page / "lines.json"

        seen: set[int] = set()

        def on_line(engine: str, index: int, total: int, _text: str) -> None:
            # Several engines read the same page, so count distinct lines
            # rather than readings, or a two-engine page reports 70 of 35.
            seen.add(index)
            with self._lock:
                progress = self.progress.get(page)
                if progress is not None:
                    progress.lines_read = len(seen)
                    progress.lines = total
                    progress.engine = engine
                    progress.read_indices = sorted(seen)
                    progress.frame += 1
                    self.version += 1

        readings = transcribe_page(
            manifest, self.project.stage("htr"),
            list(htr.get("engines", ["kraken", "vlm"])), htr, force=force,
            on_line=on_line,
        )
        for error in readings.errors[:3]:
            self._note(page, error)
        if not readings.readings:
            raise RuntimeError("no engine could read this page")

    def _settle(self, page: str, force: bool) -> None:
        from .transcribe import adjudicate_page

        htr = self.project.config().get("htr", {})
        stats = adjudicate_page(
            self.project.stage("layout") / page / "lines.json",
            self.project.stage("htr"), self.project.stage("consensus"), htr)
        self._note(page, f"{stats.get('lines', 0)} line(s), "
                         f"{stats.get('review_lines', 0)} to check")


#: One pipeline per book, kept for the life of the process.
_pipelines: dict[str, Pipeline] = {}
_pipelines_lock = threading.Lock()


def read_so_far(project: Project, page: str) -> list[int]:
    """Line indices read on this page right now, if it is in flight."""
    with _pipelines_lock:
        pipeline = _pipelines.get(project.slug)
    if pipeline is None:
        return []
    with pipeline._lock:
        progress = pipeline.progress.get(page)
        return list(progress.read_indices) if progress else []


def for_project(project: Project) -> Pipeline:
    with _pipelines_lock:
        pipeline = _pipelines.get(project.slug)
        if pipeline is None:
            pipeline = Pipeline(project)
            _pipelines[project.slug] = pipeline
        return pipeline
