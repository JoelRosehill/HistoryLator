"""One book per project, on disk, with the human's edits kept apart.

A project is a directory. Nothing about it is held in a database or in server
memory, which is the whole point: the work is a family heirloom being
transcribed over months, and it must survive the server being closed, moved to
another machine, restored from a backup, or opened by hand in a text editor
long after this program is gone.

    projects/<slug>/
        project.yaml        this book's settings, a copy of the profile
        data/00_raw/        the photographs, irreplaceable
        data/01_normalized/ ... 07_translation/   derived, rebuildable
        edits/<page>.json   what the human typed

The edits directory is the one the family owns. Everything under `data/` can be
regenerated from the photographs by running the pipeline again; `edits/` cannot
be regenerated from anything, so it is written atomically, never overwritten by
a pipeline stage, and seeded from the machine's output only when it does not
already exist.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import CONFIG_DIR, PROJECT_ROOT

PROJECTS_DIR = Path(os.environ.get("HISTORYLATOR_PROJECTS", PROJECT_ROOT / "projects"))

#: The pipeline's own directory names, in order. Kept here so the server can
#: report progress per stage without importing every stage module.
STAGE_DIRS = {
    "raw": "00_raw",
    "restored": "01_normalized",
    "layout": "02_layout",
    "htr": "03_htr",
    "consensus": "04_consensus",
    "verified": "05_verified",
    "reading": "06_reading",
    "translation": "07_translation",
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".heic"}

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(title: str) -> str:
    """A directory name from a book title.

    Restrictive on purpose. This becomes a path segment and arrives from a web
    form, so anything that is not a plain lowercase word is dropped rather than
    escaped: there is no legitimate book title that needs a slash in its folder.

    Latvian and German letters are folded to their base letter first, so
    "Dienasgrāmata" becomes "dienasgramata" rather than a row of dashes. The
    title itself keeps its diacritics; only the folder name is flattened.
    """
    folded = unicodedata.normalize("NFKD", title.strip().lower())
    folded = folded.replace("ß", "ss").replace("ø", "o").replace("đ", "d")
    folded = folded.replace("'", "").replace("\u2019", "")  # possessives close up
    ascii_only = "".join(ch for ch in folded if not unicodedata.combining(ch))
    slug = _SLUG_RE.sub("-", ascii_only).strip("-")
    return slug[:60] or "book"


def write_atomic(path: Path, text: str) -> None:
    """Write via a temporary file in the same directory, then rename.

    A half-written edits file is worse than no edits file: it loses the page
    and it loses it silently. Rename is atomic on the same filesystem, so a
    crash mid-save leaves either the old version or the new one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@dataclass
class PageStatus:
    """Where one page has got to, and what a human still owes it."""

    page: str
    has_image: bool = False
    restored: bool = False
    lines: int = 0
    transcribed: bool = False
    de_done: int = 0
    de_total: int = 0
    lv_done: int = 0
    lv_total: int = 0

    @property
    def de_complete(self) -> bool:
        return self.de_total > 0 and self.de_done >= self.de_total

    @property
    def lv_complete(self) -> bool:
        return self.lv_total > 0 and self.lv_done >= self.lv_total

    @property
    def state(self) -> str:
        """One word for the page list. Ordered by what to do next."""
        if not self.has_image:
            return "missing"
        if not self.restored:
            return "new"
        if not self.transcribed:
            return "scanned"
        if not self.de_complete:
            return "checking"
        if not self.lv_complete:
            return "translating"
        return "done"

    def as_dict(self) -> dict:
        return {
            "page": self.page, "state": self.state, "lines": self.lines,
            "de_done": self.de_done, "de_total": self.de_total,
            "lv_done": self.lv_done, "lv_total": self.lv_total,
        }


@dataclass
class Project:
    slug: str
    root: Path
    title: str = ""
    created: float = 0.0

    # --- paths -------------------------------------------------------------

    @property
    def data(self) -> Path:
        return self.root / "data"

    def stage(self, name: str) -> Path:
        return self.data / STAGE_DIRS[name]

    @property
    def edits(self) -> Path:
        return self.root / "edits"

    @property
    def thumbs(self) -> Path:
        return self.data / "_thumbs"

    @property
    def config_path(self) -> Path:
        return self.root / "project.yaml"

    def config(self) -> dict:
        if self.config_path.exists():
            with self.config_path.open(encoding="utf-8") as fh:
                return yaml.safe_load(fh) or {}
        return {}

    # --- pages -------------------------------------------------------------

    def raw_image(self, page: str) -> Path | None:
        for path in sorted(self.stage("raw").glob(f"{page}.*")):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                return path
        return None

    def page_names(self) -> list[str]:
        """Every page this project knows about, raw or derived, in order."""
        names: set[str] = set()
        raw = self.stage("raw")
        if raw.is_dir():
            names.update(p.stem for p in raw.iterdir()
                         if p.suffix.lower() in IMAGE_SUFFIXES)
        restored = self.stage("restored")
        if restored.is_dir():
            names.update(p.stem for p in restored.glob("*.png"))
        # A page whose photograph has been archived off this machine still has
        # transcription and translation attached to it, and must not vanish
        # from the book because of where its image now lives.
        consensus = self.stage("consensus")
        if consensus.is_dir():
            names.update(p.stem for p in consensus.glob("*.json"))
        if self.edits.is_dir():
            names.update(p.stem for p in self.edits.glob("*.json")
                         if ".corrupt-" not in p.name)
        return sorted(names)

    def status(self, page: str) -> PageStatus:
        st = PageStatus(page=page, has_image=self.raw_image(page) is not None)
        st.restored = (self.stage("restored") / f"{page}.png").exists()

        manifest = self.stage("layout") / page / "lines.json"
        if manifest.exists():
            try:
                st.lines = len(json.loads(manifest.read_text(encoding="utf-8"))["lines"])
            except (json.JSONDecodeError, KeyError):
                st.lines = 0
        st.transcribed = (self.stage("consensus") / f"{page}.json").exists()

        edits = self.read_edits(page)
        de = edits.get("de", {}).get("lines", [])
        lv = edits.get("lv", {}).get("segments", [])
        st.de_total, st.de_done = len(de), sum(1 for x in de if x.get("done"))
        st.lv_total, st.lv_done = len(lv), sum(1 for x in lv if x.get("done"))
        return st

    def progress(self) -> dict:
        """Book-level counts, for the one number on the header bar."""
        pages = [self.status(p) for p in self.page_names()]
        return {
            "pages": len(pages),
            "scanned": sum(1 for p in pages if p.transcribed),
            "de_checked": sum(1 for p in pages if p.de_complete),
            "translated": sum(1 for p in pages if p.lv_complete),
            "de_lines_done": sum(p.de_done for p in pages),
            "de_lines_total": sum(p.de_total for p in pages),
            "lv_done": sum(p.lv_done for p in pages),
            "lv_total": sum(p.lv_total for p in pages),
        }

    # --- the human's edits -------------------------------------------------

    def edits_path(self, page: str) -> Path:
        return self.edits / f"{page}.json"

    def read_edits(self, page: str) -> dict:
        path = self.edits_path(page)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            # A corrupt edits file must not take the page down with it. Keep
            # the bad copy so nothing is destroyed, and carry on from the
            # machine output, which is at least a starting point.
            path.rename(path.with_suffix(f".corrupt-{int(time.time())}.json"))
            return {}

    def write_edits(self, page: str, data: dict) -> None:
        data["page"] = page
        data["updated"] = time.time()
        write_atomic(self.edits_path(page),
                     json.dumps(data, indent=1, ensure_ascii=False))

    def as_dict(self) -> dict:
        return {"slug": self.slug, "title": self.title or self.slug,
                "created": self.created, **self.progress()}


def _meta_path(root: Path) -> Path:
    return root / "project.json"


def load(slug: str) -> Project | None:
    root = PROJECTS_DIR / slug
    if not root.is_dir() or slugify(slug) != slug:
        return None
    meta = {}
    if _meta_path(root).exists():
        try:
            meta = json.loads(_meta_path(root).read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
    return Project(slug=slug, root=root, title=meta.get("title", slug),
                   created=float(meta.get("created", 0)))


def listing() -> list[Project]:
    if not PROJECTS_DIR.is_dir():
        return []
    found = [load(p.name) for p in sorted(PROJECTS_DIR.iterdir()) if p.is_dir()]
    return [p for p in found if p is not None]


def create(title: str, profile: str = "lite") -> Project:
    """Make a new book. Fails rather than merging into an existing one."""
    slug = slugify(title)
    root = PROJECTS_DIR / slug
    if root.exists():
        raise FileExistsError(f"a project called {slug!r} already exists")

    for name in STAGE_DIRS.values():
        (root / "data" / name).mkdir(parents=True, exist_ok=True)
    (root / "edits").mkdir(parents=True, exist_ok=True)

    source = CONFIG_DIR / f"{profile}.yaml"
    if not source.exists():
        source = CONFIG_DIR / "project.yaml"
    shutil.copy(source, root / "project.yaml")

    write_atomic(_meta_path(root), json.dumps(
        {"title": title.strip() or slug, "created": time.time(),
         "profile": profile}, indent=1, ensure_ascii=False))
    return load(slug)  # type: ignore[return-value]
