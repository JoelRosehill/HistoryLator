"""Stage 1 restoration.

The red-channel result is an empirical claim about this specific book: red
ruling, blue-black ink. It is measured here rather than asserted in a comment,
so that a change to the restoration path cannot quietly undo it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from historylator import restore  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "p0054_small.jpg"


@pytest.fixture(scope="module")
def page() -> np.ndarray:
    img = cv2.imread(str(FIXTURE), cv2.IMREAD_COLOR)
    assert img is not None, f"fixture missing: {FIXTURE}"
    # Work inside the page, away from the table and the photographer's hand.
    h, w = img.shape[:2]
    return img[int(h * 0.09):int(h * 0.88), int(w * 0.14):int(w * 0.81)]


def _separation(channel: np.ndarray, ruling, ink, paper) -> float:
    """Ink contrast divided by residual ruling contrast. Higher is better."""
    c = channel.astype(np.float32)
    base = c[paper].mean()
    return abs(base - c[ink].mean()) / max(abs(base - c[ruling].mean()), 1e-6)


def test_red_channel_beats_grayscale_at_hiding_ruling(page: np.ndarray) -> None:
    ruling = restore._ruling_mask(page)
    ink = restore._ink_mask(page)
    paper = restore._paper_mask(page)

    assert ruling.any() and ink.any() and paper.any(), "masks found nothing"
    # Ruling is a small fraction of the page; if it is not, the mask is wrong.
    assert 0.005 < ruling.mean() < 0.10, f"ruling mask covers {ruling.mean():.1%}"

    red = _separation(page[:, :, 2], ruling, ink, paper)
    gray = _separation(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY), ruling, ink, paper)

    assert red > gray, f"red channel ({red:.2f}) no better than grayscale ({gray:.2f})"
    assert red / gray > 1.25, f"red channel advantage only {red / gray:.2f}x"


def test_ruling_mask_excludes_handwriting(page: np.ndarray) -> None:
    """Ruling is long and straight; handwriting is not. Overlap must be small."""
    ruling = restore._ruling_mask(page)
    ink = restore._ink_mask(page)
    overlap = (ruling & ink).sum() / max(ink.sum(), 1)
    assert overlap < 0.05, f"{overlap:.1%} of ink pixels classified as ruling"


def test_suppression_leaves_ink_intact(page: np.ndarray) -> None:
    """Inpainting the ruling must not thin or erase strokes."""
    gray = restore.select_channel(page, "red")
    ink_before = (gray < 120).sum()
    out, removed = restore.suppress_ruling(page, gray, {})
    ink_after = (out < 120).sum()

    assert removed > 0, "no ruling pixels were removed"
    assert ink_after >= ink_before * 0.97, (
        f"ink lost: {ink_before:,} -> {ink_after:,}"
    )


def test_flatten_illumination_reduces_gradient(page: np.ndarray) -> None:
    gray = restore.select_channel(page, "red")
    flat = restore.flatten_illumination(gray)

    def spread(a: np.ndarray) -> float:
        # Mean brightness per horizontal band; a lit-unevenly page varies a lot.
        bands = np.array_split(a.astype(np.float32), 8, axis=0)
        return float(np.std([b.mean() for b in bands]))

    assert spread(flat) < spread(gray), "illumination gradient not reduced"


def _synthetic_page(skew: float) -> np.ndarray:
    """A page of text-like bars at a known angle.

    Testing the estimator against a re-rotated photograph is circular: the
    rotation itself introduces border artefacts that the estimator then has to
    fight. Synthetic input gives an unambiguous ground truth.
    """
    img = np.full((900, 700), 235, np.uint8)
    rng = np.random.default_rng(0)
    for row in range(24):
        y = 40 + row * 34
        x = 60
        while x < 620:
            width = int(rng.integers(12, 42))
            height = int(rng.integers(9, 15))
            cv2.rectangle(img, (x, y), (x + width, y + height), int(rng.integers(30, 70)), -1)
            x += width + int(rng.integers(6, 16))
    if abs(skew) < 0.01:
        return img
    m = cv2.getRotationMatrix2D((350, 450), skew, 1.0)
    return cv2.warpAffine(img, m, (700, 900), flags=cv2.INTER_CUBIC, borderValue=235)


@pytest.mark.parametrize("truth", [-3.0, -1.5, -0.5, 0.0, 0.7, 2.0, 4.0])
def test_skew_estimator_recovers_known_rotation(truth: float) -> None:
    estimated = restore.estimate_skew(_synthetic_page(truth))
    # The estimator reports the correction, so it should negate the applied skew.
    assert abs(estimated + truth) < 0.25, f"applied {truth:+.1f}, estimated {estimated:+.2f}"


def test_skew_estimate_is_stable_on_the_real_page(page: np.ndarray) -> None:
    """Page 54's text is close to level once the page itself is cropped out."""
    gray = restore.select_channel(page, "red")
    assert abs(restore.estimate_skew(gray)) < 2.0


def test_manual_crop_overrides_detection() -> None:
    crops = restore.manual_crops()
    assert "p0054" in crops, "page 54 override missing from data/00_raw/crops.yaml"
    x0, y0, x1, y1 = crops["p0054"]
    assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
