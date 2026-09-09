"""Stage 0: accept or reject a photograph, while the book is still on the table.

This is the only stage whose value is entirely in its timing. Every check here
could be run months later, and would then be useless: the finding would be "page
137 is out of focus" with the book two hundred miles away. Run during the
session it is "re-shoot these eleven pages", which takes ten minutes.

So the thresholds are deliberately strict and the output is deliberately a list
of page numbers in page order, to be worked through with the book open.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import DATA_DIR, project
from .restore import estimate_skew, locate_page, select_channel

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@dataclass
class PageCheck:
    """The verdict on one photograph."""

    name: str
    sha256: str = ""
    width: int = 0
    height: int = 0
    long_edge: int = 0
    sharpness: float = 0.0
    mean_luma: float = 0.0
    clipped_fraction: float = 0.0
    skew_deg: float = 0.0
    rejections: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.rejections

    def summary(self) -> str:
        verdict = "OK  " if self.ok else "SHOOT AGAIN"
        return (
            f"{verdict} {self.name}  {self.width}x{self.height} "
            f"sharp={self.sharpness:.0f} luma={self.mean_luma:.0f} "
            f"clipped={self.clipped_fraction:.1%} skew={self.skew_deg:+.1f}"
        )


@dataclass
class SessionReport:
    checks: list[PageCheck] = field(default_factory=list)
    exif_warnings: list[str] = field(default_factory=list)

    @property
    def rejected(self) -> list[PageCheck]:
        return [c for c in self.checks if not c.ok]

    def reshoot_list(self) -> str:
        """The only output that matters during a session."""
        if not self.rejected:
            return "Nothing to re-shoot."
        lines = [f"Re-shoot {len(self.rejected)} of {len(self.checks)} pages:"]
        for check in self.rejected:
            lines.append(f"  {check.name}: {'; '.join(check.rejections)}")
        return "\n".join(lines)


def file_digest(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, so a silently altered original is detectable later."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def sharpness(gray: np.ndarray) -> float:
    """Variance of the Laplacian: high for crisp edges, low for blur.

    Measured on the page interior only. A sharp table edge or a hand at the frame
    border would otherwise rescue the score of a page whose writing is soft,
    which is the exact failure this is meant to catch.
    """
    height, width = gray.shape[:2]
    interior = gray[int(height * 0.15):int(height * 0.85), int(width * 0.15):int(width * 0.85)]
    if interior.size == 0:
        interior = gray
    return float(cv2.Laplacian(interior, cv2.CV_64F).var())


def clipped_highlight_fraction(gray: np.ndarray) -> float:
    """Of the pixels that are paper, what fraction has lost all detail.

    Clipped paper is unrecoverable: the faint end of a stroke that landed in the
    clipped range is simply gone, and no restoration brings it back.

    Expressed as a share of paper rather than of the frame, and measured on the
    whole photograph rather than the located page. Both matter. Page location is
    driven by texture, and a blown region has no texture, so measuring inside the
    located box looks exactly where clipping cannot be and reports a clean page.
    A ratio over paper pixels is also immune to how much table is in shot.
    """
    paper = gray >= 180
    if not paper.any():
        return 0.0
    return float((gray[paper] >= 250).mean())


def read_exif(path: Path) -> dict[str, str]:
    """Camera settings, where the file carries them."""
    try:
        from PIL import Image, ExifTags
    except ImportError:  # pragma: no cover - Pillow is a hard dependency
        return {}
    try:
        with Image.open(path) as image:
            raw = getattr(image, "_getexif", lambda: None)() or {}
    except Exception:
        return {}
    names = {v: k for k, v in ExifTags.TAGS.items()}
    wanted = ("FocalLength", "ISOSpeedRatings", "FNumber", "WhiteBalance", "ExposureTime")
    out: dict[str, str] = {}
    for key in wanted:
        tag = names.get(key)
        if tag is not None and tag in raw:
            out[key] = str(raw[tag])
    return out


def check_page(path: Path, cfg: dict) -> PageCheck:
    """Run every gate on one photograph."""
    check = PageCheck(name=path.name)

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        check.rejections.append("unreadable image file")
        return check

    check.sha256 = file_digest(path)
    check.height, check.width = bgr.shape[:2]
    check.long_edge = max(check.width, check.height)

    minimum = int(cfg.get("min_long_edge_px", 2400))
    target = int(cfg.get("target_long_edge_px", 3500))
    if check.long_edge < minimum:
        check.rejections.append(
            f"only {check.long_edge}px on the long edge, need {minimum}"
        )
    elif check.long_edge < target:
        check.warnings.append(f"{check.long_edge}px is usable but below the {target}px target")

    # Measure inside the page, so the surrounding scene cannot skew the numbers.
    (x0, y0, x1, y1), _ = locate_page(bgr, path.stem)
    page = bgr[y0:y1, x0:x1]
    if page.size == 0:
        page = bgr
    gray = select_channel(page, "red")

    check.sharpness = sharpness(gray)
    if check.sharpness < float(cfg.get("min_sharpness", 120.0)):
        check.rejections.append(
            f"out of focus or shaken (sharpness {check.sharpness:.0f}, "
            f"need {cfg.get('min_sharpness', 120.0):.0f})"
        )

    check.mean_luma = float(gray.mean())
    low = float(cfg.get("min_mean_luma", 90))
    high = float(cfg.get("max_mean_luma", 225))
    if check.mean_luma < low:
        check.rejections.append(f"underexposed (mean {check.mean_luma:.0f}, need {low:.0f})")
    elif check.mean_luma > high:
        check.rejections.append(f"overexposed (mean {check.mean_luma:.0f}, max {high:.0f})")

    # Deliberately the full frame, not the located page: see the docstring.
    check.clipped_fraction = clipped_highlight_fraction(select_channel(bgr, "red"))
    max_clipped = float(cfg.get("max_clipped_highlight_frac", 0.02))
    if check.clipped_fraction > max_clipped:
        # This is also how overexposure usually presents. Ink drags the mean
        # luma down far enough that a badly overexposed page can still sit
        # inside the luma band while most of its paper is already clipped.
        check.rejections.append(
            f"highlights blown on {check.clipped_fraction:.1%} of the paper "
            f"(max {max_clipped:.1%}); faint strokes there are unrecoverable"
        )

    check.skew_deg = estimate_skew(gray)
    max_skew = float(cfg.get("max_skew_deg", 3.0))
    if abs(check.skew_deg) > max_skew:
        check.rejections.append(
            f"page is {abs(check.skew_deg):.1f} degrees off square (max {max_skew:.1f})"
        )

    return check


def check_exif_drift(records: list[tuple[str, dict[str, str]]]) -> list[str]:
    """Flag camera settings that changed part-way through a session.

    A focal length or aperture that shifts mid-shoot almost always means the rig
    was knocked, and the pages after the change may be framed or focused
    differently from the ones before.
    """
    warnings: list[str] = []
    for key in ("FocalLength", "FNumber", "WhiteBalance", "ISOSpeedRatings"):
        seen: dict[str, str] = {}
        for name, exif in records:
            value = exif.get(key)
            if value is None:
                continue
            if value not in seen:
                seen[value] = name
        if len(seen) > 1:
            where = ", ".join(f"{v}={k}" for k, v in list(seen.items())[:3])
            warnings.append(f"{key} changed during the session ({where}); was the rig moved?")
    return warnings


def check_session(
    src_dir: Path | None = None, cfg: dict | None = None
) -> SessionReport:
    """Check every photograph in a directory."""
    src_dir = Path(src_dir or DATA_DIR / "00_raw")
    cfg = cfg if cfg is not None else project().get("capture", {})

    pages = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    report = SessionReport()
    exif_records: list[tuple[str, dict[str, str]]] = []

    for path in pages:
        check = check_page(path, cfg)
        report.checks.append(check)
        exif = read_exif(path)
        if exif:
            exif_records.append((path.name, exif))

    report.exif_warnings = check_exif_drift(exif_records)
    return report


def write_manifest(report: SessionReport, out_path: Path) -> Path:
    """Record every page's digest and measurements.

    The digests are the point: raw photographs are the one irreplaceable artifact
    here, and this is what proves months later that the file on disk is the file
    that came out of the camera.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "pages": [asdict(check) for check in report.checks],
                "exif_warnings": report.exif_warnings,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_path
