"""Run the pipeline behind the web page, one book at a time.

Scanning 250 photographs is minutes of work per page and hours in total, so it
cannot happen inside a request. It runs on a thread, reports where it has got
to, and can be stopped.

Three properties matter more than speed here.

**A page that fails must not stop the book.** A single unreadable photograph is
common and is the operator's problem to fix later; taking the other 249 down
with it is not acceptable. Every page is caught individually and recorded.

**Stopping must not corrupt anything.** Cancellation is checked between pages,
never inside one, so a stopped job leaves whole pages finished and whole pages
untouched, with nothing half-written.

**Restarting must be cheap.** Every stage writes its output to disk and skips
work it has already done, so closing the laptop and re-running the scan
tomorrow resumes rather than repeats. The expensive stage, transcription,
already caches per page and per engine.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from .projects import Project

log = logging.getLogger(__name__)

#: The stages a scan runs, in order, and what to call them in the interface.
SCAN_STEPS = [
    ("restore", "Cleaning the photograph"),
    ("layout", "Finding the lines"),
    ("htr", "Reading the handwriting"),
    ("adjudicate", "Settling disagreements"),
]


@dataclass
class Job:
    """A running scan. Read by the web page, written by the worker thread."""

    kind: str = "scan"
    total: int = 0
    done: int = 0
    page: str = ""
    step: str = ""
    state: str = "idle"        # idle | running | done | cancelled | failed
    started: float = 0.0
    finished: float = 0.0
    messages: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    _cancel: threading.Event = field(default_factory=threading.Event)

    def cancel(self) -> None:
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def note(self, message: str) -> None:
        # Bounded, because a 250-page run would otherwise grow a log in memory
        # that nobody reads and the browser has to download on every poll.
        self.messages.append(message)
        del self.messages[:-40]

    def as_dict(self) -> dict:
        elapsed = (self.finished or time.time()) - self.started if self.started else 0
        remaining = 0.0
        if self.done and self.state == "running":
            remaining = (elapsed / self.done) * (self.total - self.done)
        return {
            "kind": self.kind, "state": self.state, "total": self.total,
            "done": self.done, "page": self.page, "step": self.step,
            "elapsed": round(elapsed), "remaining": round(remaining),
            "messages": self.messages[-12:], "errors": self.errors[-12:],
        }


class Runner:
    """One job per project at a time, kept in memory for the page to poll."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def get(self, slug: str) -> Job:
        with self._lock:
            return self._jobs.get(slug) or Job()

    def busy(self, slug: str) -> bool:
        return self.get(slug).state == "running"

    def cancel(self, slug: str) -> bool:
        job = self.get(slug)
        if job.state != "running":
            return False
        job.cancel()
        return True

    def start_scan(self, project: Project, pages: list[str] | None = None,
                   force: bool = False) -> Job:
        if self.busy(project.slug):
            raise RuntimeError("this book is already being scanned")

        names = pages if pages is not None else project.page_names()
        job = Job(total=len(names), state="running", started=time.time())
        with self._lock:
            self._jobs[project.slug] = job

        thread = threading.Thread(
            target=self._scan, args=(project, names, job, force),
            name=f"scan-{project.slug}", daemon=True,
        )
        thread.start()
        return job

    # --- the worker --------------------------------------------------------

    def _scan(self, project: Project, names: list[str], job: Job, force: bool) -> None:
        try:
            for name in names:
                if job.cancelled:
                    job.state = "cancelled"
                    job.note(f"stopped before {name}")
                    return
                job.page = name
                try:
                    self._scan_page(project, name, job, force)
                except Exception as exc:
                    # One bad photograph is normal and is the operator's to
                    # fix. Losing the other 249 pages to it is not.
                    job.errors.append(f"{name}: {type(exc).__name__}: {exc}")
                    log.warning("scan failed for %s\n%s", name, traceback.format_exc())
                job.done += 1
            job.state = "done"
            job.step = ""
            job.page = ""
        except Exception as exc:
            job.state = "failed"
            job.errors.append(f"{type(exc).__name__}: {exc}")
            log.exception("scan thread died")
        finally:
            job.finished = time.time()

    def _scan_page(self, project: Project, name: str, job: Job, force: bool) -> None:
        import cv2

        from .layout import layout_page, write_lines
        from .restore import restore_page
        from .transcribe import adjudicate_page, transcribe_page

        cfg = project.config()
        source = project.raw_image(name)
        if source is None:
            raise FileNotFoundError("no photograph for this page")

        restored_path = project.stage("restored") / f"{name}.png"
        if force or not restored_path.exists():
            job.step = SCAN_STEPS[0][1]
            image, report = restore_page(source, cfg.get("restore", {}))
            restored_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(restored_path), image)
            for warning in report.warnings:
                job.note(f"{name}: {warning}")

        manifest = project.stage("layout") / name / "lines.json"
        if force or not manifest.exists():
            job.step = SCAN_STEPS[1][1]
            page, report = layout_page(restored_path, cfg.get("layout", {}))
            write_lines(page, report, project.stage("layout"))
            for warning in report.warnings:
                job.note(f"{name}: {warning}")

        job.step = SCAN_STEPS[2][1]
        htr_cfg = cfg.get("htr", {})
        readings = transcribe_page(
            manifest, project.stage("htr"),
            list(htr_cfg.get("engines", ["kraken", "vlm"])), htr_cfg, force=force,
        )
        for error in readings.errors[:5]:
            job.note(f"{name}: {error}")

        job.step = SCAN_STEPS[3][1]
        stats = adjudicate_page(manifest, project.stage("htr"),
                                project.stage("consensus"), htr_cfg)
        job.note(f"{name}: {stats.get('lines', 0)} line(s), "
                 f"{stats.get('review_lines', 0)} to check")


#: One runner for the process. The server is a single process by design, so
#: there is no coordination problem to solve and no reason to invent one.
runner = Runner()
