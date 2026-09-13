"""Stage 1a: put the photograph square before anything tries to read it.

Everything downstream assumes the page is flat, upright and rectangular. Line
tracing assumes it, the recognition engines assume it, and the reviewer sees
the result. A frame that is rotated, tilted or shot from an angle breaks all of
them at once, and it breaks them quietly: the pipeline still produces 35 lines
of plausible German, they are just the wrong 35 lines.

Three faults are corrected here, in the order that each one makes the next
measurable.

**Which way up.** A page shot sideways or upside down. Nothing else can be
measured until this is right, because every later test assumes the writing runs
left to right.

**Perspective.** A camera that is not exactly above the page centre turns a
rectangle into a trapezoid. No rotation fixes that: the top of the page is a
different size from the bottom, so a single angle cannot straighten both. The
page is found as a four-cornered shape and warped back to a rectangle.

**Rotation.** What is left after the warp, which is small, and is handled by
the existing deskew in `restore`.

The capture guide asks for a tripod pointing straight down with a matte black
card behind the page, and when that is followed the page is a bright
quadrilateral on a dark ground and all of this is easy. It is written to cope
when it is not followed, because the first photographs of any book are taken
before anybody reads the guide.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class CorrectionReport:
    """What the layer did to the frame, and what it was unsure about."""

    page_found: str = ""          # corners | manual | whole-frame
    quarter_turns: int = 0        # 90-degree steps applied
    keystone_deg: float = 0.0     # how far from rectangular the page looked
    corner_angles: tuple = ()
    output_size: tuple = ()
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        turn = f"turned {self.quarter_turns * 90} deg " if self.quarter_turns else ""
        return (f"page={self.page_found} {turn}"
                f"keystone={self.keystone_deg:.1f} deg "
                f"-> {self.output_size[0]}x{self.output_size[1]}"
                if self.output_size else f"page={self.page_found}")


# --- which way up ----------------------------------------------------------


def _line_sharpness(gray: np.ndarray) -> float:
    """How strongly this orientation separates text lines from the gaps.

    Writing running left to right gives a row profile of alternating peaks and
    troughs. Turn the page ninety degrees and the same profile flattens out,
    because every row now crosses every line of text.
    """
    small = cv2.resize(gray, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    _, ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    profile = (ink > 0).sum(axis=1).astype(np.float32)
    if profile.mean() <= 0:
        return 0.0
    return float(profile.var() / (profile.mean() ** 2))


def _text_bands(ink: np.ndarray) -> tuple[list[tuple[int, int]], np.ndarray]:
    profile = (ink > 0).sum(axis=1).astype(np.float32)
    smoothed = cv2.GaussianBlur(profile.reshape(-1, 1), (1, 9), 0).ravel()
    if smoothed.max() <= 0:
        return [], profile

    threshold = smoothed.max() * 0.25
    bands, start = [], None
    for i, above in enumerate(np.append(smoothed > threshold, False)):
        if above and start is None:
            start = i
        elif not above and start is not None:
            if i - start >= 4:
                bands.append((start, i))
            start = None
    return bands, profile


def _ragged_edge_says_upright(ink: np.ndarray) -> bool | None:
    """Prose is aligned down one side and ragged down the other.

    Every line starts at the left margin and stops wherever the last word
    ended, so the starts line up and the ends do not. Turned upside down the
    two swap. Measured on page 54 the starts scatter by 38 pixels against 56
    for the ends, and inverted, 67 against 39.

    None when there are too few lines to tell.
    """
    bands, _ = _text_bands(ink)
    starts, ends = [], []
    for y0, y1 in bands:
        columns = np.nonzero((ink[y0:y1] > 0).sum(axis=0))[0]
        if columns.size > 20:
            starts.append(int(columns.min()))
            ends.append(int(columns.max()))
    if len(starts) < 5:
        return None
    return float(np.std(starts)) < float(np.std(ends))


def _ascenders_say_upright(ink: np.ndarray) -> bool | None:
    """Latin script reaches further above the writing than below it.

    More letters carry ascenders than descenders, and capitals are all
    ascender. So the ink thins out further above the densest row of a line
    than below it, and turning the page over reverses that.

    A weaker signal than the ragged edge, 43 pixels against 41 on page 54, and
    kept because it fails differently: it does not care whether the text is
    aligned left, centred, or set in a column.
    """
    bands, profile = _text_bands(ink)
    if len(bands) < 5:
        return None

    above, below = [], []
    for y0, y1 in bands:
        peak = y0 + int(np.argmax(profile[y0:y1]))
        floor = profile[peak] * 0.06
        low = peak
        while low > 0 and profile[low] > floor:
            low -= 1
        high = peak
        while high < len(profile) - 1 and profile[high] > floor:
            high += 1
        above.append(peak - low)
        below.append(high - peak)
    return float(np.mean(above)) > float(np.mean(below))


def reads_upright(gray: np.ndarray) -> tuple[bool, bool]:
    """Whether the writing is the right way up, and whether that is certain.

    Two independent cues, and the page is only turned over when both agree.
    Turning a page that was already upright is the worst outcome available
    here: every stage downstream still runs, still produces confident text,
    and the text is upside down.
    """
    small = cv2.resize(gray, (0, 0), fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)
    _, ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    ragged = _ragged_edge_says_upright(ink)
    ascenders = _ascenders_say_upright(ink)
    votes = [v for v in (ragged, ascenders) if v is not None]
    if not votes:
        return True, False
    if len(votes) == 2 and votes[0] != votes[1]:
        return True, False      # disagreement: leave it alone
    return votes[0], True


def quarter_turns(gray: np.ndarray) -> int:
    """How many 90-degree turns put this page the right way up.

    Whether the page is on its side is easy and is decided by the profile.
    Whether it is upside down is not, and is decided by two independent cues
    that must agree; see `reads_upright`.
    """
    upright = _line_sharpness(gray)
    sideways = _line_sharpness(cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE))

    # A clear margin, because on a page with few lines the two are close and
    # turning a page that was already upright is much worse than leaving a
    # marginal one alone.
    turns = 1 if sideways > upright * 1.35 else 0
    candidate = cv2.rotate(gray, cv2.ROTATE_90_CLOCKWISE) if turns else gray
    right_way_up, certain = reads_upright(candidate)
    if certain and not right_way_up:
        turns = (turns + 2) % 4
    return turns


def turn(image: np.ndarray, turns: int) -> np.ndarray:
    for _ in range(turns % 4):
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return image


# --- finding the page ------------------------------------------------------


def order_corners(points: np.ndarray) -> np.ndarray:
    """Corners as top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    total = points.sum(axis=1)
    diff = np.diff(points, axis=1).ravel()
    return np.array([
        points[np.argmin(total)],   # top-left has the smallest x+y
        points[np.argmin(diff)],    # top-right has the smallest y-x
        points[np.argmax(total)],   # bottom-right
        points[np.argmax(diff)],    # bottom-left
    ], dtype=np.float32)


def _corner_angles(quad: np.ndarray) -> list[float]:
    angles = []
    for i in range(4):
        a, b, c = quad[(i - 1) % 4], quad[i], quad[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cosine = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
        angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))))
    return angles


def edge_contrast(bgr: np.ndarray, quad: np.ndarray, band: float = 0.02) -> float:
    """How much brighter it is just inside this outline than just outside.

    The test of whether a quadrilateral is a page edge at all. The capture
    guide asks for a matte black card behind the page, and when that is done
    the answer is unmistakable: measured on page 54 photographed that way it is
    0.78, and on the same page photographed across a dinner table with a plate,
    a hand and the facing page in shot it is 0.27.

    Expressed as a share of the page's own brightness rather than in grey
    levels, so a dark grey card and an underexposed frame both still pass.
    """
    height, width = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    centre = quad.mean(axis=0)
    step = max(6, int(band * max(height, width)))

    def offset(pixels: float) -> np.ndarray:
        arms = quad - centre
        lengths = np.linalg.norm(arms, axis=1, keepdims=True) + 1e-9
        return (centre + arms * (1 - pixels / lengths)).astype(np.int32)

    inner = np.zeros((height, width), np.uint8)
    cv2.fillPoly(inner, [offset(0)], 255)
    cv2.fillPoly(inner, [offset(3 * step)], 0)

    outer = np.zeros((height, width), np.uint8)
    cv2.fillPoly(outer, [offset(-3 * step)], 255)
    cv2.fillPoly(outer, [offset(0)], 0)

    if inner.sum() == 0 or outer.sum() == 0:
        return 0.0
    inside = float(gray[inner > 0].mean())
    outside = float(gray[outer > 0].mean())
    return (inside - outside) / max(inside, 1.0)


#: Below this the outline is not a page edge. A controlled capture scores about
#: 0.78 and an uncontrolled one about 0.27, so the line sits well clear of both.
MIN_EDGE_CONTRAST = 0.45


def find_page_quad(bgr: np.ndarray) -> np.ndarray | None:
    """The page's four corners in the frame, or None if it cannot be trusted.

    The capture guide asks for a matte black card behind the page, which makes
    this the easy problem it should be: one bright shape on a dark ground. Both
    detectors below look for that shape, one by brightness and one by edges,
    and whichever produces a more convincing quadrilateral wins.

    Returning None is a real answer and the common one on an uncontrolled
    photograph. A wrong quadrilateral warps the writing into nonsense, which is
    far worse than not warping it at all.
    """
    height, width = bgr.shape[:2]
    scale = 900.0 / max(height, width)
    small = cv2.resize(bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), 2.0)

    candidates: list[np.ndarray] = []

    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    candidates.extend(_quads_from(bright))

    edges = cv2.Canny(gray, 40, 130)
    edges = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    candidates.extend(_quads_from(edges))

    frame_area = small.shape[0] * small.shape[1]
    best, best_score = None, 0.0
    for quad in candidates:
        area = cv2.contourArea(quad)
        share = area / frame_area
        if not 0.18 <= share <= 0.97:
            continue
        angles = _corner_angles(quad)
        # A page photographed from any sane position still has four corners
        # near ninety degrees. Anything further out is a shadow or a plate.
        if max(abs(a - 90) for a in angles) > 30:
            continue
        # The decisive test. Without it, a photograph taken across a table
        # returns the whole frame as a confident quadrilateral: the corner
        # angles look fine, the area looks fine, and the page inside it is
        # warped along with the plate, the hand and the facing page.
        contrast = edge_contrast(small, quad)
        if contrast < MIN_EDGE_CONTRAST:
            continue

        squareness = 1.0 - max(abs(a - 90) for a in angles) / 90.0
        score = share * squareness * contrast
        if score > best_score:
            best, best_score = quad, score

    if best is None:
        return None
    return order_corners(best / scale)


def _quads_from(mask: np.ndarray) -> list[np.ndarray]:
    """Four-cornered shapes in a binary mask, largest first."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found: list[np.ndarray] = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        for epsilon in (0.02, 0.04, 0.06):
            approx = cv2.approxPolyDP(hull, epsilon * perimeter, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                found.append(approx.reshape(4, 2).astype(np.float32))
                break
        else:
            # Not a clean quadrilateral. Its minimum-area rectangle still is,
            # and on a page with a rounded corner or a thumb over an edge that
            # is the better answer.
            box = cv2.boxPoints(cv2.minAreaRect(hull))
            if cv2.contourArea(box) > 0:
                found.append(box.astype(np.float32))
    return found


def keystone(quad: np.ndarray) -> float:
    """How far from rectangular the page looked, in degrees.

    Zero means the camera was square to the page. Large values mean it was off
    to one side, and the warp below is doing real work rather than rounding.
    """
    return float(max(abs(a - 90) for a in _corner_angles(quad)))


def rectify(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Warp the four corners back to a rectangle.

    The output is sized from the longer of each pair of opposite edges, so the
    part of the page that was furthest from the camera is scaled up to match
    the near part rather than the near part being squeezed down. Nothing that
    was photographed is thrown away to make the shape fit.
    """
    top_left, top_right, bottom_right, bottom_left = quad
    width = int(round(max(np.linalg.norm(top_right - top_left),
                          np.linalg.norm(bottom_right - bottom_left))))
    height = int(round(max(np.linalg.norm(bottom_left - top_left),
                           np.linalg.norm(bottom_right - top_right))))
    width, height = max(width, 8), max(height, 8)

    target = np.array([[0, 0], [width - 1, 0],
                       [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), target)
    return cv2.warpPerspective(image, matrix, (width, height),
                               flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


# --- the layer -------------------------------------------------------------


def correct(bgr: np.ndarray, manual: list[float] | None = None,
            cfg: dict | None = None) -> tuple[np.ndarray, CorrectionReport]:
    """Put one photograph square. Returns the corrected frame and what was done.

    `manual` is a per-page override from `data/00_raw/crops.yaml`, either four
    numbers for a box or eight for four corners, all as fractions of the frame.
    A hand-placed override always wins: on a photograph taken across a dinner
    table, with a plate and a hand in shot, a person can see the page in a
    second and no detector reliably can.
    """
    cfg = cfg or {}
    report = CorrectionReport()
    height, width = bgr.shape[:2]

    if cfg.get("upright", True):
        report.quarter_turns = quarter_turns(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        if report.quarter_turns:
            bgr = turn(bgr, report.quarter_turns)
            height, width = bgr.shape[:2]
            report.warnings.append(
                f"the photograph was {report.quarter_turns * 90} degrees out and "
                "has been turned upright"
            )

    quad = None
    if manual and len(manual) == 8:
        quad = order_corners(
            np.array(manual, dtype=np.float32).reshape(4, 2) * [width, height])
        report.page_found = "manual"
    elif manual and len(manual) == 4:
        x0, y0, x1, y1 = manual
        quad = np.array([[x0 * width, y0 * height], [x1 * width, y0 * height],
                         [x1 * width, y1 * height], [x0 * width, y1 * height]],
                        dtype=np.float32)
        report.page_found = "manual"
    elif cfg.get("find_page", True):
        quad = find_page_quad(bgr)
        report.page_found = "corners" if quad is not None else "whole-frame"
    else:
        report.page_found = "whole-frame"

    if quad is None:
        report.output_size = (width, height)
        report.warnings.append(
            "no page edge was found in this frame, so nothing was "
            "straightened. The page has to stand out from what is behind it: "
            "shoot it on a matte black card as the capture guide asks, or put "
            "this page's corners in data/00_raw/crops.yaml."
        )
        return bgr, report

    report.corner_angles = tuple(round(a, 1) for a in _corner_angles(quad))
    report.keystone_deg = keystone(quad)
    if report.keystone_deg > 12:
        report.warnings.append(
            f"the camera was well off square ({report.keystone_deg:.0f} deg of "
            "keystone). It has been corrected, but the far edge of the page is "
            "being stretched and will be softer than the near edge."
        )

    out = rectify(bgr, quad)
    report.output_size = (out.shape[1], out.shape[0])
    return out, report
