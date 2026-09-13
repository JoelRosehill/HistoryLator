"""Stage 1: turn a camera original into something an HTR engine can read.

The ordering matters. Ruling suppression runs on the raw colour image, because
it depends on colour information that grayscale conversion throws away.
Illumination flattening runs next, while the page is still whole. Deskew and
crop run last, once the content is clean enough to measure reliably.

Nothing here binarizes. Modern HTR performs better on grayscale, and
binarization discards faint strokes irreversibly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import DATA_DIR, project
from .correct import CorrectionReport

log = logging.getLogger(__name__)


@dataclass
class RestoreReport:
    """What happened to one page, for the pilot review and the audit trail."""

    source: Path
    channel: str
    ruling_pixels_removed: int = 0
    skew_corrected_deg: float = 0.0
    #: What the geometry layer did to the frame before any of this ran.
    geometry: "CorrectionReport | None" = None
    #: How much the text slope changes between the top and bottom of the page.
    line_slope_spread_deg: float = 0.0
    page_box: tuple[int, int, int, int] | None = None
    page_source: str = ""
    shadow_trim: tuple[int, int] | None = None
    crop_box: tuple[int, int, int, int] | None = None
    ink_contrast: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        box = f"{self.crop_box}" if self.crop_box else "none"
        geometry = ""
        if self.geometry:
            turn = (f"turned {self.geometry.quarter_turns * 90} deg "
                    if self.geometry.quarter_turns else "")
            geometry = f"{turn}keystone={self.geometry.keystone_deg:.1f} deg "
        return (
            f"{self.source.name}: page={self.page_source} channel={self.channel} "
            f"ruling={self.ruling_pixels_removed:,}px "
            + geometry
            + f"skew={self.skew_corrected_deg:+.2f} deg "
            f"line-slope-spread={self.line_slope_spread_deg:.1f} deg "
            f"shadow={self.shadow_trim} "
            f"crop={box} contrast={self.ink_contrast:.0f}"
        )


# --------------------------------------------------------------------------
# Page location
# --------------------------------------------------------------------------
#
# On a controlled capture the page is the only thing in frame and this is
# trivial. On a legacy snapshot with a table, a plate and a hand in shot it is
# genuinely hard, and not worth perfecting: Stage 0 exists to remove the
# problem at source. So detection is best-effort, every result is sanity
# checked, and a per-page manual box in data/00_raw/crops.yaml always wins.


def manual_crops() -> dict[str, list[float]]:
    """Per-page crop overrides, as fractions of frame width and height.

    Format, keyed by image stem:

        p0054: [0.09, 0.03, 0.80, 0.89]   # x0, y0, x1, y1
    """
    path = DATA_DIR / "00_raw" / "crops.yaml"
    if not path.exists():
        return {}
    import yaml

    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def locate_page(bgr: np.ndarray, stem: str = "") -> tuple[tuple[int, int, int, int], str]:
    """Find the page within the frame. Returns the box and how it was found.

    A written page is dense fine detail; tablecloth, crockery and skin are
    smooth. Edge density separates them well enough to find the page when it
    is reasonably isolated, and the sanity check below catches the cases where
    it does not.
    """
    h, w = bgr.shape[:2]

    override = manual_crops().get(stem)
    if override:
        x0, y0, x1, y1 = override
        return (int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)), "manual"

    scale = 900.0 / max(h, w)
    small = cv2.resize(bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 1.0), 40, 120)
    density = cv2.blur(edges.astype(np.float32) / 255.0, (45, 45))
    if density.max() <= 0:
        return (0, 0, w, h), "whole-frame"

    mask = (density > density.max() * 0.30).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return (0, 0, w, h), "whole-frame"

    largest = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    x, y, bw, bh, _ = stats[largest]
    box = (
        int(x / scale), int(y / scale), int((x + bw) / scale), int((y + bh) / scale)
    )

    covered = (bw * bh) / float(small.shape[0] * small.shape[1])
    if not 0.15 <= covered <= 0.85:
        # Detection swallowed the background or found only a fragment.
        return (0, 0, w, h), f"whole-frame (detection covered {covered:.0%})"
    return box, "auto"


def select_channel(bgr: np.ndarray, mode: str = "red") -> np.ndarray:
    """Reduce colour to a single channel chosen to hide the ruling.

    The ledger's ruling is printed in red-orange and the ink is blue-black.
    Red ruling reflects strongly in the red channel and so sits close to paper
    white there, while blue-black ink absorbs red and stays dark. Measured on
    page 54, the red channel separates ink from ruling 52% better than a
    standard luminance conversion.

    `auto` picks whichever channel maximises that separation, for pages where
    the ink or the ruling differs.
    """
    if mode == "gray":
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if mode == "red":
        return bgr[:, :, 2].copy()
    if mode != "auto":
        raise ValueError(f"unknown channel mode: {mode!r}")

    ruling = _ruling_mask(bgr)
    ink = _ink_mask(bgr)
    paper = _paper_mask(bgr)
    if not (ruling.any() and ink.any() and paper.any()):
        return bgr[:, :, 2].copy()

    best, best_ratio = "red", -1.0
    candidates = {
        "blue": bgr[:, :, 0],
        "green": bgr[:, :, 1],
        "red": bgr[:, :, 2],
        "gray": cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
    }
    for name, ch in candidates.items():
        c = ch.astype(np.float32)
        base = c[paper].mean()
        d_rule = abs(base - c[ruling].mean())
        d_ink = abs(base - c[ink].mean())
        ratio = d_ink / max(d_rule, 1e-6)
        if ratio > best_ratio:
            best, best_ratio = name, ratio
    log.debug("auto channel: %s (ratio %.2f)", best, best_ratio)
    return candidates[best].copy()


def _ink_mask(bgr: np.ndarray) -> np.ndarray:
    b, _, r = bgr[:, :, 0].astype(np.int16), None, bgr[:, :, 2].astype(np.int16)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Ink is dark and, being blue-black, is not red-dominant.
    return (gray < 120) & ((r - b) < 5)


def _paper_mask(bgr: np.ndarray) -> np.ndarray:
    b, r = bgr[:, :, 0].astype(np.int16), bgr[:, :, 2].astype(np.int16)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return (gray > 195) & ((r - b) < 40)


def _ruling_mask(bgr: np.ndarray, redness_thresh: int = 45, min_run: int = 90) -> np.ndarray:
    """Pixels belonging to a printed ruling line.

    Red dominance alone is not enough: aged paper is warm and would match. The
    run-length opening keeps only pixels that are part of a long straight
    horizontal or vertical stroke, which the ruling is and the handwriting
    is not.
    """
    b, r = bgr[:, :, 0].astype(np.int16), bgr[:, :, 2].astype(np.int16)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    candidate = (((r - b) > redness_thresh) & (gray < 200)).astype(np.uint8)

    horizontal = cv2.morphologyEx(
        candidate, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_run, 1))
    )
    vertical = cv2.morphologyEx(
        candidate, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_run))
    )
    return (horizontal | vertical).astype(bool)


def suppress_ruling(bgr: np.ndarray, gray: np.ndarray, cfg: dict) -> tuple[np.ndarray, int]:
    """Inpaint what the channel choice could not hide.

    Only ruling pixels that are not also ink are touched. Where a rule passes
    behind a letter, the ink wins and the pixel is left alone, so strokes are
    never cut. This is why the mask is subtracted rather than applied directly.
    """
    ruling = _ruling_mask(
        bgr,
        redness_thresh=cfg.get("ruling_redness_threshold", 45),
        min_run=cfg.get("ruling_min_run_px", 90),
    )
    ink = _ink_mask(bgr)
    # Dilate ink slightly so antialiased stroke edges are protected too.
    ink_guard = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)

    target = ruling & ~ink_guard
    if not target.any():
        return gray, 0

    out = cv2.inpaint(gray, target.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return out, int(target.sum())


def flatten_illumination(gray: np.ndarray, sigma: int = 75) -> np.ndarray:
    """Remove the lighting gradient by dividing out a blurred copy of the page.

    The blur is wide enough to contain no letter detail, so what remains is the
    illumination field. Dividing by it equalises a page lit brighter on one
    side without touching stroke contrast.
    """
    f = gray.astype(np.float32) + 1.0
    background = cv2.GaussianBlur(f, (0, 0), sigma)
    flat = f / np.maximum(background, 1.0)
    lo, hi = np.percentile(flat, [0.5, 99.5])
    flat = np.clip((flat - lo) / max(hi - lo, 1e-6), 0, 1)
    return (flat * 255).astype(np.uint8)


def estimate_skew(gray: np.ndarray, max_deg: float = 8.0) -> float:
    """Find the rotation that makes horizontal text lines sharpest.

    Level text produces a strongly peaked horizontal projection profile and
    tilted text a smeared one, so the angle maximising the variance of that
    profile is the page's skew.

    Two details matter. The ink threshold is taken after a local illumination
    flatten, because on an unevenly lit page a raw percentile threshold selects
    the dark corner rather than the writing. And the search runs on a central
    crop, because border pixels introduced by an earlier rotation form long
    horizontal streaks that bias the estimate back towards zero.
    """
    if gray.size == 0:
        return 0.0

    # Inset past any border artefacts before measuring.
    h, w = gray.shape
    inset_y, inset_x = int(h * 0.08), int(w * 0.08)
    core = gray[inset_y:h - inset_y, inset_x:w - inset_x]
    if core.size < 10_000:
        core = gray

    flat = flatten_illumination(core, sigma=max(25, min(core.shape) // 12))
    threshold, _ = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = (flat < threshold).astype(np.float32)
    if ink.sum() < 500:
        return 0.0

    scale = min(1.0, 700.0 / max(core.shape))
    small = cv2.resize(ink, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    centre = (sw / 2, sh / 2)
    # Measure only the middle, so rotation never pulls empty corners into view.
    my0, my1 = int(sh * 0.15), int(sh * 0.85)
    mx0, mx1 = int(sw * 0.15), int(sw * 0.85)

    def score(angle: float) -> float:
        m = cv2.getRotationMatrix2D(centre, angle, 1.0)
        r = cv2.warpAffine(small, m, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0)
        return float(r[my0:my1, mx0:mx1].sum(axis=1).var())

    # Coarse pass, then refine around the winner.
    best = max(np.arange(-max_deg, max_deg + 0.01, 0.5), key=score)
    finer = np.arange(best - 0.5, best + 0.51, 0.05)
    return float(max(finer, key=score))


def _sheared_profile(mask: np.ndarray, slope: float, margin: int) -> np.ndarray:
    """Ink summed along lines of the given slope, over a fixed valid window.

    The window matters more than the shear. Shearing an image grows it, and the
    new rows are empty; scoring the whole result then rewards the most extreme
    slope on offer for padding the picture with blanks. Measured that way,
    every zone of page 54 returned the edge of the search range. Counting only
    the rows every column can reach removes the bias, and the same estimator
    then recovers a known synthetic shear to within a hundredth of a degree.
    """
    height, width = mask.shape
    pad = margin + 1
    matrix = np.float32([[1, 0, 0], [slope, 1, pad]])
    # A fixed output height, tall enough for the steepest candidate, and no
    # trimming. Every candidate is then scored on the same number of rows over
    # the same total ink, so the only thing the score can reflect is how
    # tightly the shear gathers that ink into lines.
    #
    # Both alternatives are biased. Sizing the output to each slope pads the
    # steep ones with empty rows and rewards them for it: measured that way,
    # every zone of page 54 returned whatever limit the search was given.
    # Trimming to each slope's valid window does the reverse, discarding more
    # blank margin the steeper the shear.
    sheared = cv2.warpAffine(mask, matrix, (width, height + 2 * pad),
                             flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return sheared.sum(axis=1)


def _profile_sharpness(profile: np.ndarray) -> float:
    """How strongly the profile separates lines from the gaps between them."""
    if profile.size == 0 or profile.mean() <= 0:
        return 0.0
    return float(profile.var() / (profile.mean() ** 2))


def text_slope(mask: np.ndarray, limit: float = 0.12, steps: int = 97) -> float:
    """The shear that would make this block's text lines horizontal."""
    margin = int(np.ceil(limit * mask.shape[1]))
    candidates = np.linspace(-limit, limit, steps)
    scores = [_profile_sharpness(_sheared_profile(mask, s, margin)) for s in candidates]
    return float(candidates[int(np.argmax(scores))])


def slope_field(gray: np.ndarray, zones: int = 9) -> np.ndarray:
    """The text slope at every row, because one angle is not enough here.

    Page 54 is already deskewed: measured over the whole page the best angle is
    0.00 degrees, so a rotation has nothing left to correct. Measured in
    horizontal zones it runs from +3.0 degrees at the top to -1.7 at the
    bottom, a swing of nearly five degrees, because the hand drifts down the
    page and a bound book does not lie flat. At +3 degrees a line falls 74
    pixels across the page while being 48 pixels tall, which is why a straight
    band that starts on one line ends on the next.

    The drift is smooth, so a straight line is fitted through the zone
    measurements rather than interpolating them. That rejects the noise of any
    one zone, and a zone is only three or four lines of text.
    """
    mask = _ink_mask_binary(gray)
    height = gray.shape[0]
    edges = np.linspace(0, height, zones + 1)

    centres: list[float] = []
    slopes: list[float] = []
    for i in range(zones):
        centre = (edges[i] + edges[i + 1]) / 2
        # Overlapping windows: each zone is measured on more text than it
        # covers, so neighbouring estimates cannot disagree wildly.
        half = (edges[i + 1] - edges[i]) * 0.8
        block = mask[int(max(centre - half, 0)):int(min(centre + half, height))]
        if block.sum() < 800:
            continue
        centres.append(centre)
        slopes.append(text_slope(block))

    if len(centres) < 3:
        return np.zeros(height, dtype=np.float32)
    fit = np.polyfit(centres, slopes, 1)
    return np.polyval(fit, np.arange(height)).astype(np.float32)


def _ink_mask_binary(gray: np.ndarray) -> np.ndarray:
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return (mask > 0).astype(np.float32)


def flatten_lines(gray: np.ndarray, zones: int = 9) -> tuple[np.ndarray, float]:
    """Shear each row until the writing runs level, and say how much it moved.

    Every column is translated vertically, never scaled, so letter shapes reach
    the recognition engines and the reviewer exactly as the writer made them.
    """
    slopes = slope_field(gray, zones)
    spread = float(np.degrees(np.arctan(slopes.max())) -
                   np.degrees(np.arctan(slopes.min())))
    if spread < 0.15 and abs(slopes).max() < 0.004:
        return gray, 0.0   # already level; do not resample for nothing

    height, width = gray.shape[:2]
    # Shear about the middle of the page rather than the left edge, so the
    # correction is split between the two margins instead of pushing the whole
    # right-hand side off the picture. It halves how far any pixel travels.
    xs = np.arange(width, dtype=np.float32) - width / 2
    map_x = np.tile(np.arange(width, dtype=np.float32), (height, 1))
    map_y = (np.arange(height, dtype=np.float32).reshape(-1, 1)
             - slopes.reshape(-1, 1) * xs.reshape(1, -1)).astype(np.float32)

    # Fill from outside the page with paper, never by repeating the edge row.
    # Replicating it smears the last line of writing downwards into a band of
    # fake ink, and the segmenter then reports it as an extra line of text.
    paper = float(np.median(gray))
    flat = cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=paper)
    return flat, spread


def rotate(gray: np.ndarray, degrees: float) -> np.ndarray:
    if abs(degrees) < 0.05:
        return gray
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(
        gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def trim_edge_shadows(
    gray: np.ndarray, max_dark_fraction: float = 0.15, max_trim: float = 0.12
) -> tuple[np.ndarray, tuple[int, int]]:
    """Cut the binding shadow running down the gutter edge of the page.

    A bound book photographed flat still curves into its spine, leaving a dark
    band at one edge. Left in, it does two kinds of damage that are easy to miss
    because neither looks like an error: every line crop begins with a black
    smudge that the transcription engines then have to read past, and the ink
    extent of every line starts at the shadow rather than at the writing, which
    destroys the left-margin signal that paragraph detection depends on.

    The discriminator is column darkness measured down the whole page. On page
    54 the shadow columns are 38-83% dark while text columns are about 1%, since
    handwriting is sparse in any single column. Trimming is bounded and only
    ever works inward from an edge, so it cannot reach into the text block.
    """
    height, width = gray.shape[:2]
    if height == 0 or width == 0:
        return gray, (0, width)

    coverage = (gray < 120).mean(axis=0)
    limit = max(1, int(width * max_trim))

    # Take the furthest offending column within the limit rather than the first
    # clean one, so a one-column gap in the shadow does not end the trim early.
    left = 0
    for x in range(limit):
        if coverage[x] > max_dark_fraction:
            left = x + 1
    right = width
    for x in range(width - 1, width - limit - 1, -1):
        if coverage[x] > max_dark_fraction:
            right = x
    if right <= left:
        return gray, (0, width)
    return gray[:, left:right], (left, right)


def crop_to_textblock(gray: np.ndarray, margin: int = 40) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Trim to the written area plus a margin.

    Uses a coarse ink density map rather than a raw threshold so that a dark
    table edge or a stray shadow at the frame border cannot drag the crop out
    to the full image.
    """
    ink = (gray < np.percentile(gray, 25)).astype(np.uint8)
    density = cv2.blur(ink.astype(np.float32), (61, 61))
    strong = density > (density.max() * 0.18)
    if not strong.any():
        return gray, (0, 0, gray.shape[1], gray.shape[0])

    ys, xs = np.where(strong)
    h, w = gray.shape
    x0 = max(int(xs.min()) - margin, 0)
    y0 = max(int(ys.min()) - margin, 0)
    x1 = min(int(xs.max()) + margin, w)
    y1 = min(int(ys.max()) + margin, h)
    return gray[y0:y1, x0:x1], (x0, y0, x1, y1)


def restore_page(path: Path, cfg: dict | None = None) -> tuple[np.ndarray, RestoreReport]:
    """Run the full restoration on one page image."""
    cfg = cfg if cfg is not None else project().get("restore", {})
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"could not read image: {path}")

    report = RestoreReport(source=path, channel=cfg.get("channel", "red"))

    # Geometry first. Everything below measures ink statistics, and a frame
    # that is rotated or shot from an angle poisons the channel choice, the
    # skew estimate and the crop alike. See correct.py.
    from .correct import correct as square_up

    bgr, geometry = square_up(bgr, manual_crops().get(path.stem),
                              cfg.get("geometry", {}))
    report.geometry = geometry
    report.page_source = geometry.page_found
    report.warnings.extend(geometry.warnings)

    if geometry.page_found == "whole-frame":
        # The page could not be found as a shape. Fall back to the texture
        # detector, which cannot fix an angle but can at least cut the plate
        # and the tablecloth out of the frame.
        (px0, py0, px1, py1), how = locate_page(bgr, "")
        if not how.startswith("whole-frame"):
            bgr = bgr[py0:py1, px0:px1]
            report.page_box = (px0, py0, px1, py1)
            report.page_source = f"texture ({how})"

    mode = cfg.get("channel", "red")
    gray = select_channel(bgr, mode)

    if cfg.get("suppress_ruling", True):
        gray, removed = suppress_ruling(bgr, gray, cfg)
        report.ruling_pixels_removed = removed

    gray = flatten_illumination(gray, cfg.get("illumination_sigma", 75))

    if cfg.get("deskew", True):
        angle = estimate_skew(gray)
        gray = rotate(gray, angle)
        report.skew_corrected_deg = angle
        if abs(angle) > 5.0:
            report.warnings.append(f"large skew corrected ({angle:+.1f} deg); check framing")

    # Deskew turns the page; this turns each line. They are different faults:
    # a global rotation cannot fix a slope that changes down the page, and on
    # page 54 the rotation is already optimal at zero while the lines still
    # swing five degrees from top to bottom.
    if cfg.get("flatten_lines", True):
        gray, spread = flatten_lines(gray, int(cfg.get("flatten_zones", 9)))
        report.line_slope_spread_deg = spread
        if spread > 6.0:
            report.warnings.append(
                f"the writing slopes {spread:.1f} deg differently between the top "
                "and bottom of this page; it has been flattened, but check the "
                "line crops"
            )

    gray, shadow_box = trim_edge_shadows(gray)
    report.shadow_trim = (shadow_box[0], gray.shape[1] + shadow_box[0])

    gray, box = crop_to_textblock(gray)
    report.crop_box = box

    dark = np.percentile(gray, 5)
    light = np.percentile(gray, 95)
    report.ink_contrast = float(light - dark)
    if report.ink_contrast < 90:
        report.warnings.append(f"low ink contrast ({report.ink_contrast:.0f}); consider re-shooting")

    return gray, report
