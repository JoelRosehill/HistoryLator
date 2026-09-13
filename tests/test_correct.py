"""Stage 1a: putting a crooked photograph square.

Every test here breaks a good capture in a known way and checks what comes
back, because the failure this layer prevents is silent. A page warped wrongly
still produces 35 lines of confident German; they are simply the wrong words,
and nothing downstream can tell.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from historylator import correct as C  # noqa: E402
from historylator import layout  # noqa: E402

RESTORED = ROOT / "data" / "01_normalized" / "p0054.png"


def _page() -> np.ndarray:
    """A clean page to photograph badly."""
    if RESTORED.exists():
        return cv2.cvtColor(cv2.imread(str(RESTORED), cv2.IMREAD_GRAYSCALE),
                            cv2.COLOR_GRAY2BGR)
    # A plausible stand-in when the fixture is absent: left-aligned lines of
    # varying length, with ascenders, on pale paper.
    page = np.full((1400, 900, 3), 236, np.uint8)
    rng = np.random.default_rng(7)
    for i, y in enumerate(range(120, 1280, 44)):
        end = 820 if i % 7 else 500 + int(rng.integers(0, 120))
        page[y + 8:y + 22, 90:end] = 40
        for x in range(110, end - 40, 70):
            page[y - 6:y + 8, x:x + 5] = 40        # ascenders, above the writing
        for x in range(150, end - 90, 190):
            page[y + 22:y + 30, x:x + 5] = 40      # descenders, fewer and shorter
    return page


def shoot(page: np.ndarray, rotate: float = 0.0, tilt=(0, 0, 0, 0),
          margin: float = 0.30, background: int = 28):
    """A photograph of the page: dark card behind it, then camera geometry."""
    height, width = page.shape[:2]
    pad_x, pad_y = int(width * margin), int(height * margin)
    canvas = np.full((height + 2 * pad_y, width + 2 * pad_x, 3), background, np.uint8)
    canvas += np.random.default_rng(0).integers(
        0, 12, canvas.shape, dtype=np.uint8)     # a little texture on the card
    frame_h, frame_w = canvas.shape[:2]

    source = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    target = np.float32([[pad_x, pad_y], [pad_x + width - 1, pad_y],
                         [pad_x + width - 1, pad_y + height - 1], [pad_x, pad_y + height - 1]])
    nudge = np.float32(tilt).reshape(4, 1) * np.float32([width, height])
    target = target + nudge * np.float32([[1, 1], [-1, 1], [-1, -1], [1, -1]])

    matrix = cv2.getPerspectiveTransform(source, target)
    shot = cv2.warpPerspective(page, matrix, (frame_w, frame_h), dst=canvas.copy(),
                               borderMode=cv2.BORDER_TRANSPARENT, flags=cv2.INTER_CUBIC)
    corners = cv2.perspectiveTransform(source.reshape(-1, 1, 2), matrix).reshape(4, 2)

    if rotate:
        spin = cv2.getRotationMatrix2D((frame_w / 2, frame_h / 2), rotate, 1.0)
        shot = cv2.warpAffine(shot, spin, (frame_w, frame_h),
                              borderValue=(background,) * 3)
        corners = cv2.transform(corners.reshape(-1, 1, 2), spin).reshape(4, 2)
    return shot, C.order_corners(corners)


# --- finding the page ------------------------------------------------------


BREAKAGES = [
    ("square on", 0.0, (0, 0, 0, 0)),
    ("rotated 4 degrees", 4.0, (0, 0, 0, 0)),
    ("rotated -7 degrees", -7.0, (0, 0, 0, 0)),
    ("rotated 25 degrees", 25.0, (0, 0, 0, 0)),
    ("camera off to one side", 0.0, (0.04, 0.04, 0, 0)),
    ("camera high and left", 3.0, (0.05, 0.02, 0.01, 0.03)),
    ("strong tilt and rotation", -6.0, (0.07, 0.01, 0.02, 0.06)),
]


@pytest.mark.parametrize("name,rotate,tilt", BREAKAGES)
def test_the_page_is_found_wherever_the_camera_was(name, rotate, tilt) -> None:
    page = _page()
    shot, truth = shoot(page, rotate, tilt)
    found = C.find_page_quad(shot)

    assert found is not None, f"the page was not found: {name}"
    error = float(np.mean(np.linalg.norm(found - truth, axis=1)))
    assert error < max(shot.shape) * 0.012, (
        f"{name}: corners are {error:.0f}px out"
    )


def test_a_frame_with_no_page_in_it_is_left_alone() -> None:
    """Returning nothing is a real answer. A wrong quadrilateral warps the
    writing into nonsense, which is far worse than not warping it."""
    noise = np.random.default_rng(1).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    out, report = C.correct(noise)

    assert report.page_found == "whole-frame"
    assert out.shape == noise.shape
    assert any("no page edge" in w for w in report.warnings)


def test_a_hand_placed_override_always_wins() -> None:
    """On a photograph taken across a dinner table, with a plate and a hand in
    shot, a person sees the page in a second and no detector reliably does."""
    page = _page()
    shot, _ = shoot(page, rotate=3.0)
    height, width = shot.shape[:2]

    out, report = C.correct(shot, manual=[0.25, 0.25, 0.75, 0.75])
    assert report.page_found == "manual"
    assert abs(out.shape[1] - width * 0.5) <= 2
    assert abs(out.shape[0] - height * 0.5) <= 2


def test_an_override_may_give_four_corners_not_just_a_box() -> None:
    page = _page()
    shot, truth = shoot(page, rotate=5.0, tilt=(0.03, 0.01, 0, 0.02))
    height, width = shot.shape[:2]
    corners = (truth / [width, height]).ravel().tolist()

    out, report = C.correct(shot, manual=corners)
    assert report.page_found == "manual"
    assert abs(out.shape[0] / out.shape[1] - page.shape[0] / page.shape[1]) < 0.06


# --- the warp --------------------------------------------------------------


def test_a_tilted_page_comes_back_rectangular() -> None:
    page = _page()
    shot, _ = shoot(page, rotate=2.0, tilt=(0.06, 0.01, 0.01, 0.05))
    out, report = C.correct(shot)

    assert report.keystone_deg > 1.0, "the tilt was not even noticed"
    # Re-finding the page in the corrected frame must now give right angles.
    again = C.find_page_quad(out)
    if again is not None:
        assert C.keystone(again) < 2.5, "the page is still not rectangular"


def test_the_warp_keeps_the_page_proportions() -> None:
    """Sized from the longer of each pair of opposite edges, so the far side of
    the page is scaled up to match the near side rather than the near side
    being squeezed down. Nothing photographed is thrown away to fit."""
    page = _page()
    shot, _ = shoot(page, tilt=(0.05, 0.05, 0, 0))
    out, _ = C.correct(shot)

    wanted = page.shape[0] / page.shape[1]
    assert abs(out.shape[0] / out.shape[1] - wanted) < 0.08


def test_a_big_keystone_is_called_out() -> None:
    page = _page()
    shot, _ = shoot(page, tilt=(0.14, 0.02, 0.02, 0.13))
    _, report = C.correct(shot)
    assert any("keystone" in w for w in report.warnings)


# --- which way up ----------------------------------------------------------


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_a_page_shot_sideways_or_upside_down_is_turned_back(turns) -> None:
    page = cv2.cvtColor(_page(), cv2.COLOR_BGR2GRAY)
    shot = page.copy()
    for _ in range((4 - turns) % 4):
        shot = cv2.rotate(shot, cv2.ROTATE_90_CLOCKWISE)

    assert C.quarter_turns(shot) == turns
    recovered = C.turn(shot, C.quarter_turns(shot))
    assert recovered.shape == page.shape
    assert float(np.mean(np.abs(recovered.astype(int) - page.astype(int)))) < 1


def test_upside_down_needs_both_cues_to_agree() -> None:
    """Turning a page that was already upright is the worst outcome available:
    every stage still runs, still produces confident text, and the text is
    upside down. So a disagreement means leave it alone."""
    page = cv2.cvtColor(_page(), cv2.COLOR_BGR2GRAY)
    upright, certain = C.reads_upright(page)
    assert upright and certain

    flipped, certain_flipped = C.reads_upright(cv2.rotate(page, cv2.ROTATE_180))
    assert certain_flipped and not flipped


def test_a_page_with_too_little_text_is_not_turned_over_on_a_guess() -> None:
    nearly_blank = np.full((800, 600), 240, np.uint8)
    nearly_blank[400:414, 100:500] = 40
    upright, certain = C.reads_upright(nearly_blank)
    assert upright is True and certain is False


# --- end to end ------------------------------------------------------------


@pytest.mark.skipif(not RESTORED.exists(), reason="page 54 fixture not present")
@pytest.mark.parametrize("name,rotate,tilt", BREAKAGES)
def test_a_broken_photograph_still_yields_the_right_lines(name, rotate, tilt, tmp_path) -> None:
    """The measurement that matters. Page 54 has 35 lines in the hand
    transcription, and it must still have 35 after being photographed badly
    and put square again."""
    shot, _ = shoot(_page(), rotate, tilt)
    fixed, _ = C.correct(shot)

    path = tmp_path / "fixed.png"
    cv2.imwrite(str(path), cv2.cvtColor(fixed, cv2.COLOR_BGR2GRAY))
    _, report = layout.layout_page(path)

    assert len(report.lines) == 35, f"{name}: found {len(report.lines)} lines"
    assert report.warnings == [], f"{name}: {report.warnings}"


def test_a_cluttered_photograph_is_refused_rather_than_guessed_at() -> None:
    """The failure this layer must not have.

    Without an edge test, a photograph taken across a table returns the whole
    frame as a confident quadrilateral: the corner angles look right, the area
    looks right, and the page is warped along with the plate, the hand and the
    facing page. Every stage downstream then runs on it and produces confident
    text from a distorted image.

    The page has to stand out from what is behind it. When it does not, the
    honest answer is to change nothing and say so.
    """
    raw = ROOT / "data" / "00_raw" / "p0054.jpg"
    if not raw.exists():
        pytest.skip("the uncontrolled photograph is not present")

    frame = cv2.imread(str(raw))
    out, report = C.correct(frame)

    assert report.page_found == "whole-frame"
    assert out.shape == frame.shape, "a frame it could not read was warped anyway"
    assert any("black card" in w or "crops.yaml" in w for w in report.warnings)


def test_the_edge_test_separates_a_controlled_capture_from_a_cluttered_one() -> None:
    page = _page()
    shot, truth = shoot(page, rotate=3.0)
    assert C.edge_contrast(shot, truth) > C.MIN_EDGE_CONTRAST

    raw = ROOT / "data" / "00_raw" / "p0054.jpg"
    if not raw.exists():
        pytest.skip("the uncontrolled photograph is not present")
    frame = cv2.imread(str(raw))
    height, width = frame.shape[:2]
    whole = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    assert C.edge_contrast(frame, whole) < C.MIN_EDGE_CONTRAST
