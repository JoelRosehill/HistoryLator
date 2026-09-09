"""Stage 2: find the text lines and cut them out.

Every later stage reads line crops, never whole pages, so a segmentation error
here does not degrade the result gracefully: it silently deletes or merges text
that no downstream engine can recover. That is why the pilot gate is a human
looking at line boxes before any transcription runs.

Two segmenters. Kraken's neural model is the one to use on the real book, but it
needs a GPU and a downloaded model. The projection-profile segmenter needs
neither, runs anywhere, and is good enough on clean restored pages to check the
rest of the pipeline before any of that is set up.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import project

log = logging.getLogger(__name__)


@dataclass
class Line:
    """One text line: where it is, and what it looks like."""

    index: int
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in restored-page pixels
    ink_fraction: float = 0.0
    confidence: float = 1.0

    @property
    def height(self) -> int:
        return self.box[3] - self.box[1]

    @property
    def width(self) -> int:
        return self.box[2] - self.box[0]

    def crop(self, page: np.ndarray, pad: int = 6) -> np.ndarray:
        x0, y0, x1, y1 = self.box
        h, w = page.shape[:2]
        return page[max(y0 - pad, 0):min(y1 + pad, h), max(x0 - pad, 0):min(x1 + pad, w)]


@dataclass
class LayoutReport:
    page: str
    segmenter: str
    lines: list[Line] = field(default_factory=list)
    header_masked_px: int = 0
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if not self.lines:
            return f"{self.page}: {self.segmenter} found NO lines"
        heights = [ln.height for ln in self.lines]
        return (
            f"{self.page}: {self.segmenter} found {len(self.lines)} lines, "
            f"height {min(heights)}-{max(heights)} median {int(np.median(heights))}"
        )


def mask_header(page: np.ndarray, fraction: float) -> tuple[np.ndarray, int]:
    """Blank the printed ledger header.

    Its position is fixed by the stationery, so masking a band is both simpler
    and more reliable than detecting the words 'Monat', 'Betrag' and the rest on
    every page.
    """
    if fraction <= 0:
        return page, 0
    cut = int(page.shape[0] * fraction)
    out = page.copy()
    out[:cut, :] = 255
    return out, cut


def _ink_mask(image: np.ndarray) -> np.ndarray:
    """Boolean mask of ink, via Otsu.

    Taking the inverse-binary mask that cv2 returns, rather than re-applying the
    threshold value by hand, avoids a boundary bug: on a high-contrast page Otsu
    returns the ink value itself, so `image < threshold` selects nothing at all.
    """
    _, mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask.astype(bool)


def _ink_profile(page: np.ndarray) -> np.ndarray:
    """Row-wise ink density, smoothed to the width of a stroke."""
    profile = _ink_mask(page).astype(np.float32).sum(axis=1)
    # Smooth over roughly a stroke width so individual letters do not register
    # as separate peaks, while the gaps between lines survive.
    kernel = max(3, page.shape[0] // 400) | 1
    return cv2.GaussianBlur(profile.reshape(-1, 1), (1, kernel), 0).ravel()


def estimate_line_pitch(profile: np.ndarray) -> float:
    """Distance from one text line to the next, by autocorrelation.

    Ruled handwriting is periodic, so the ink profile correlates strongly with
    itself at a lag of exactly one line. This matters because the obvious
    reference, the median height of the detected bands, is circular: when
    descenders merge lines the bands are already too tall, and the median
    inherits the error it is supposed to catch.

    Returns 0.0 when no periodicity is found, and the caller falls back.
    """
    active = np.where(profile > profile.max() * 0.05)[0]
    if active.size < 100:
        return 0.0
    written = profile[active.min():active.max()]

    centred = written - written.mean()
    correlation = np.correlate(centred, centred, mode="full")[len(centred) - 1:]
    if correlation[0] <= 0:
        return 0.0
    correlation = correlation / correlation[0]

    lo, hi = 20, min(250, len(correlation) - 2)
    peaks = [
        (lag, correlation[lag])
        for lag in range(lo, hi)
        if correlation[lag] > correlation[lag - 1]
        and correlation[lag] >= correlation[lag + 1]
        and correlation[lag] > 0.15
    ]
    if not peaks:
        return 0.0
    # The first strong peak is the line pitch; later ones are its harmonics.
    return float(min(peaks, key=lambda item: item[0])[0])


def _split_bands(profile: np.ndarray, min_height: int) -> list[tuple[int, int]]:
    """Contiguous runs of above-threshold ink, treated as text lines.

    The threshold is a fraction of the profile's own mean rather than a constant,
    so it adapts to how densely the page is written.
    """
    if profile.max() <= 0:
        return []
    active = profile > max(profile.mean() * 0.30, profile.max() * 0.06)

    bands: list[tuple[int, int]] = []
    start = None
    for y, on in enumerate(active):
        if on and start is None:
            start = y
        elif not on and start is not None:
            if y - start >= min_height:
                bands.append((start, y))
            start = None
    if start is not None and len(active) - start >= min_height:
        bands.append((start, len(active)))
    return bands


def _split_merged_bands(
    bands: list[tuple[int, int]], profile: np.ndarray, pitch: float
) -> list[tuple[int, int]]:
    """Cut bands that are tall enough to be two lines joined by a descender.

    Handwriting connects vertically: a descender from one line reaching into the
    next leaves no clear valley between them. Where a band spans a whole multiple
    of the line pitch, split it at the quietest rows inside.
    """
    if pitch <= 0:
        return bands

    out: list[tuple[int, int]] = []
    for y0, y1 in bands:
        parts = int(round((y1 - y0) / pitch))
        if parts < 2:
            out.append((y0, y1))
            continue

        cuts = [y0]
        for k in range(1, parts):
            target = y0 + int((y1 - y0) * k / parts)
            window = max(3, int(pitch * 0.25))
            lo, hi = max(target - window, y0 + 1), min(target + window, y1 - 1)
            if lo >= hi:
                continue
            cuts.append(lo + int(np.argmin(profile[lo:hi])))
        cuts.append(y1)
        out.extend(zip(cuts[:-1], cuts[1:]))
    return out


def _horizontal_extent(page: np.ndarray, y0: int, y1: int) -> tuple[int, int]:
    """Where the ink actually starts and stops on this line."""
    columns = _ink_mask(page[y0:y1]).sum(axis=0)
    active = np.where(columns > 0)[0]
    if active.size == 0:
        return 0, page.shape[1]
    return int(active.min()), int(active.max()) + 1


def segment_projection(page: np.ndarray, min_line_height: int = 14) -> list[Line]:
    """Segment by horizontal projection profile. No model, no GPU."""
    profile = _ink_profile(page)
    pitch = estimate_line_pitch(profile)
    if pitch > 0:
        # A line is shorter than the gap between lines, so scale down from pitch.
        min_line_height = max(min_line_height, int(pitch * 0.35))

    bands = _split_bands(profile, min_line_height)
    if not bands:
        return []

    if pitch <= 0:
        pitch = float(np.median([y1 - y0 for y0, y1 in bands]))
    bands = _split_merged_bands(bands, profile, pitch)

    lines: list[Line] = []
    for i, (y0, y1) in enumerate(bands):
        if y1 - y0 < min_line_height:
            continue
        x0, x1 = _horizontal_extent(page, y0, y1)
        if x1 - x0 < min_line_height:  # a stray blot, not a line
            continue
        lines.append(
            Line(
                index=len(lines),
                box=(x0, y0, x1, y1),
                ink_fraction=float(_ink_mask(page[y0:y1, x0:x1]).mean()),
            )
        )
    return lines


def segment_kraken(page: np.ndarray, model_path: Path) -> list[Line]:
    """Segment with Kraken's neural baseline model.

    Preferred for the real book: it follows curved and skewed baselines that a
    projection profile cannot. Requires `pip install historylator[htr]` and the
    downloaded segmentation model.
    """
    try:
        from kraken import blla  # type: ignore
        from kraken.lib import vgsl  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError(
            "kraken is not installed; run `pip install 'historylator[htr]'` "
            "or use the projection segmenter"
        ) from exc

    from PIL import Image

    model = vgsl.TorchVGSLModel.load_model(str(model_path))
    result = blla.segment(Image.fromarray(page), model=model)

    lines: list[Line] = []
    for i, region in enumerate(result.lines):
        points = np.array(region.boundary, dtype=np.int32)
        x0, y0 = points.min(axis=0)
        x1, y1 = points.max(axis=0)
        lines.append(Line(index=i, box=(int(x0), int(y0), int(x1), int(y1))))
    return lines


def flag_suspicious(lines: list[Line]) -> list[str]:
    """Surface the segmentation failures that quietly destroy text.

    A merged pair of lines and a line split in half both produce plausible
    output that no later stage can detect, so they are called out here by
    comparing each line against the page's own median.
    """
    if len(lines) < 3:
        return ["fewer than three lines found; segmentation probably failed"]

    warnings: list[str] = []
    heights = np.array([ln.height for ln in lines])
    median = float(np.median(heights))

    tall = [ln.index for ln in lines if ln.height > median * 1.7]
    if tall:
        warnings.append(f"lines {tall} are unusually tall; possibly two lines merged")

    short = [ln.index for ln in lines if ln.height < median * 0.5]
    if short:
        warnings.append(f"lines {short} are unusually short; possibly split or noise")

    widths = np.array([ln.width for ln in lines])
    narrow = [ln.index for ln in lines if ln.width < float(np.median(widths)) * 0.25]
    if narrow:
        warnings.append(f"lines {narrow} are very narrow; check for stray marks")

    return warnings


def layout_page(path: Path, cfg: dict | None = None) -> tuple[np.ndarray, LayoutReport]:
    """Segment one restored page into lines."""
    cfg = cfg if cfg is not None else project().get("layout", {})
    page = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if page is None:
        raise FileNotFoundError(f"could not read restored page: {path}")

    masked, cut = mask_header(page, cfg.get("header_mask_frac", 0.11))

    model_path = Path(cfg.get("segmentation_model", ""))
    if model_path.exists():
        lines, which = segment_kraken(masked, model_path), "kraken"
    else:
        lines, which = segment_projection(masked), "projection"

    report = LayoutReport(page=path.stem, segmenter=which, lines=lines, header_masked_px=cut)
    report.warnings = flag_suspicious(lines)
    return page, report


def write_lines(page: np.ndarray, report: LayoutReport, out_dir: Path) -> Path:
    """Write line crops plus a manifest the later stages read."""
    page_dir = out_dir / report.page
    page_dir.mkdir(parents=True, exist_ok=True)

    for line in report.lines:
        cv2.imwrite(str(page_dir / f"line_{line.index:03d}.png"), line.crop(page))

    manifest = page_dir / "lines.json"
    manifest.write_text(
        json.dumps(
            {
                "page": report.page,
                "segmenter": report.segmenter,
                "header_masked_px": report.header_masked_px,
                "warnings": report.warnings,
                "lines": [asdict(line) for line in report.lines],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest
