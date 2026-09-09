"""Stage 0 capture, stages 3-4 orchestration, and review ingest.

These three exist so the pipeline runs without a hand-written step between
stages, so the tests are mostly about the joins: does the cache actually save a
model call, does the tiebreaker stay off lines it cannot help, does a reviewer's
answer reach the verified text and the training set.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from historylator import capture, ingest, transcribe  # noqa: E402
from historylator.adjudicate import Reason, adjudicate_line  # noqa: E402
from historylator.engines.base import LineReading  # noqa: E402

CAPTURE_CFG = {
    "min_long_edge_px": 2400, "target_long_edge_px": 3500, "max_skew_deg": 3.0,
    "min_sharpness": 120.0, "min_mean_luma": 90, "max_mean_luma": 225,
    "max_clipped_highlight_frac": 0.02,
}


def page_photo(long_edge: int = 2600, blur: float = 0.0, brightness: int = 0,
               skew: float = 0.0, blowout: bool = False) -> np.ndarray:
    """A synthetic photograph of a written page, spoiled to order."""
    height, width = long_edge, int(long_edge * 0.75)
    page = np.full((height, width), 205, np.uint8)
    rng = np.random.default_rng(3)
    pitch = height // 34
    for row in range(30):
        y = pitch + row * pitch
        x = int(width * 0.12)
        while x < width * 0.88:
            run = int(rng.integers(20, 70))
            cv2.rectangle(page, (x, y), (x + run, y + pitch // 2), 45, -1)
            x += run + int(rng.integers(10, 25))
    if blur > 0:
        page = cv2.GaussianBlur(page, (0, 0), blur)
    if skew:
        m = cv2.getRotationMatrix2D((width / 2, height / 2), skew, 1.0)
        page = cv2.warpAffine(page, m, (width, height), borderValue=205)
    if brightness:
        page = np.clip(page.astype(np.int16) + brightness, 0, 255).astype(np.uint8)
    if blowout:
        page[: int(height * 0.25), :] = 255
    return cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)


@pytest.fixture
def photo_dir(tmp_path: Path):
    def write(name: str, image: np.ndarray) -> Path:
        path = tmp_path / name
        cv2.imwrite(str(path), image)
        return path
    return tmp_path, write


# --- stage 0: the capture gate --------------------------------------------


def test_a_good_photograph_passes(photo_dir) -> None:
    _, write = photo_dir
    check = capture.check_page(write("p0001.png", page_photo()), CAPTURE_CFG)
    assert check.ok, check.rejections


@pytest.mark.parametrize(
    "name,image,expected",
    [
        ("blurred", page_photo(blur=4.0), "focus"),
        ("too small", page_photo(long_edge=1400), "long edge"),
        ("underexposed", page_photo(brightness=-130), "underexposed"),
        # Overexposure presents as clipping: ink drags the mean luma down
        # far enough that the luma band alone does not catch it.
        ("overexposed", page_photo(brightness=60), "highlights"),
        ("skewed", page_photo(skew=6.0), "off square"),
        ("blown highlights", page_photo(blowout=True), "highlights"),
    ],
)
def test_spoiled_photographs_are_rejected_with_the_right_reason(
    photo_dir, name: str, image: np.ndarray, expected: str
) -> None:
    _, write = photo_dir
    check = capture.check_page(write(f"{name.replace(' ', '_')}.png", image), CAPTURE_CFG)
    assert not check.ok, f"{name} was accepted"
    assert any(expected in reason for reason in check.rejections), check.rejections


def test_reshoot_list_names_the_pages(photo_dir) -> None:
    """The only output that matters during a session."""
    tmp, write = photo_dir
    write("p0001.png", page_photo())
    write("p0002.png", page_photo(blur=4.0))
    report = capture.check_session(tmp, CAPTURE_CFG)

    listing = report.reshoot_list()
    assert "p0002.png" in listing
    assert "p0001.png" not in listing
    assert len(report.rejected) == 1


def test_digest_is_stable_and_content_dependent(photo_dir) -> None:
    """Digests are what prove months later that a file is the camera's original."""
    _, write = photo_dir
    a = write("a.png", page_photo())
    b = write("b.png", page_photo(brightness=5))
    assert capture.file_digest(a) == capture.file_digest(a)
    assert capture.file_digest(a) != capture.file_digest(b)


def test_exif_drift_flags_a_moved_rig() -> None:
    records = [
        ("p0001.jpg", {"FocalLength": "50", "FNumber": "8"}),
        ("p0002.jpg", {"FocalLength": "50", "FNumber": "8"}),
        ("p0003.jpg", {"FocalLength": "35", "FNumber": "8"}),
    ]
    warnings = capture.check_exif_drift(records)
    assert any("FocalLength" in w for w in warnings)
    assert not any("FNumber" in w for w in warnings)


def test_manifest_records_every_page(photo_dir, tmp_path: Path) -> None:
    tmp, write = photo_dir
    write("p0001.png", page_photo())
    report = capture.check_session(tmp, CAPTURE_CFG)
    path = capture.write_manifest(report, tmp_path / "m.json")

    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["pages"]) == 1
    assert data["pages"][0]["sha256"]


# --- stages 3-4: orchestration --------------------------------------------


class CountingEngine:
    """Replay engine that records how many lines it was asked to read."""

    calls = 0

    def __init__(self, cfg: dict) -> None:
        self.name = cfg.get("as_engine", "counting")
        self.lines = list(cfg["source"])
        self.cursor = 0

    def read_line(self, crop):
        type(self).calls += 1
        text = self.lines[self.cursor] if self.cursor < len(self.lines) else ""
        self.cursor += 1
        return LineReading(self.name, text, 0.9)

    def read_lines(self, crops):
        return [self.read_line(c) for c in crops]


@pytest.fixture
def segmented_page(tmp_path: Path, monkeypatch):
    """A Stage 2 output directory with three line crops."""
    page_dir = tmp_path / "02_layout" / "p0001"
    page_dir.mkdir(parents=True)
    for i in range(3):
        cv2.imwrite(str(page_dir / f"line_{i:03d}.png"), np.full((50, 400), 200, np.uint8))
    (page_dir / "lines.json").write_text(
        json.dumps({"page": "p0001", "lines": [{"index": i, "box": [0, 0, 400, 50]}
                                               for i in range(3)]}),
        encoding="utf-8",
    )
    CountingEngine.calls = 0
    monkeypatch.setattr(
        transcribe, "build_engine",
        lambda kind, cfg: CountingEngine(cfg) if kind == "counting" else None,
    )
    return tmp_path, page_dir / "lines.json"


def _engine_cfg(kraken: list[str], vlm: list[str]) -> dict:
    return {
        "engines": ["kraken", "vlm"],
        "kraken": {"type": "counting", "source": kraken},
        "vlm": {"type": "counting", "source": vlm},
    }


def test_readings_are_cached_so_re_running_costs_nothing(segmented_page) -> None:
    """Transcription is GPU minutes per page; adjudication is milliseconds.

    The voting rules get tuned repeatedly, so a second pass must never pay for
    inference again.
    """
    tmp, manifest = segmented_page
    htr = tmp / "03_htr"
    lines = ["Ausser zwei", "Sie sassen", "20 Werst"]
    cfg = _engine_cfg(lines, lines)

    transcribe.transcribe_page(manifest, htr, ["kraken", "vlm"], cfg)
    first = CountingEngine.calls
    assert first == 6, "expected 3 lines x 2 engines"

    transcribe.transcribe_page(manifest, htr, ["kraken", "vlm"], cfg)
    assert CountingEngine.calls == first, "cache was ignored on the second run"


def test_force_bypasses_the_cache(segmented_page) -> None:
    tmp, manifest = segmented_page
    htr = tmp / "03_htr"
    cfg = _engine_cfg(["a", "b", "c"], ["a", "b", "c"])

    transcribe.transcribe_page(manifest, htr, ["kraken", "vlm"], cfg)
    before = CountingEngine.calls
    transcribe.transcribe_page(manifest, htr, ["kraken", "vlm"], cfg, force=True)
    assert CountingEngine.calls > before


def test_a_failing_engine_does_not_stop_the_page(segmented_page, monkeypatch) -> None:
    """Losing an engine costs a vote; raising costs the whole run."""
    tmp, manifest = segmented_page

    def build(kind, cfg):
        if cfg.get("as_engine") == "vlm":
            raise RuntimeError("CUDA out of memory")
        return CountingEngine(cfg)

    monkeypatch.setattr(transcribe, "build_engine", build)
    result = transcribe.transcribe_page(
        manifest, tmp / "03_htr", ["kraken", "vlm"], _engine_cfg(["a", "b", "c"], []))

    assert "kraken" in result.readings
    assert "vlm" not in result.readings
    assert any("CUDA out of memory" in e for e in result.errors)


def test_adjudication_reads_the_cache_and_writes_a_review_queue(segmented_page) -> None:
    tmp, manifest = segmented_page
    htr, out = tmp / "03_htr", tmp / "04_consensus"
    transcribe.transcribe_page(
        manifest, htr, ["kraken", "vlm"],
        _engine_cfg(["20 Werst weit", "Sie sassen", "Nach der Badstube"],
                    ["20 Werft weit", "Sie saßen", "Nach der Badstube"]))

    stats = transcribe.adjudicate_page(
        manifest, htr, out, cfg={"engines": ["kraken", "vlm"]}, use_tiebreak=False)

    data = json.loads((out / "p0001.json").read_text(encoding="utf-8"))
    text = " ".join(line["text"] for line in data["lines"])
    assert "Werst" in text and "sassen" in text
    assert "Werft" not in text and "saßen" not in text
    assert stats["lines_needing_review"] == 2
    assert len(data["review_items"]) == 2


def test_adjudicating_without_cached_readings_says_what_to_run(segmented_page) -> None:
    tmp, manifest = segmented_page
    with pytest.raises(FileNotFoundError, match="make htr"):
        transcribe.adjudicate_page(manifest, tmp / "03_htr", tmp / "04_consensus")


def test_tiebreak_is_asked_only_about_lines_it_can_help(segmented_page, monkeypatch) -> None:
    """A guard already decided is going to a human anyway; a third opinion costs money."""
    tmp, manifest = segmented_page
    htr, out = tmp / "03_htr", tmp / "04_consensus"

    # Line 0 unresolved, line 1 settled by a guard, line 2 unanimous.
    transcribe.transcribe_page(
        manifest, htr, ["kraken", "vlm"],
        _engine_cfg(["manch spassige Geschichte", "20 Werst weit", "Nach der Badstube"],
                    ["manch lustige Geschichte", "20 Werft weit", "Nach der Badstube"]))

    CountingEngine.calls = 0
    monkeypatch.setattr(transcribe, "build_engine",
                        lambda kind, cfg: CountingEngine({**cfg, "source": ["manch spassige Geschichte"]}))
    transcribe.adjudicate_page(
        manifest, htr, out,
        cfg={"engines": ["kraken", "vlm"], "api": {"type": "counting"}, "tiebreak_budget": 50})

    assert CountingEngine.calls == 1, "tiebreaker was called on lines it cannot settle"


def test_tiebreak_budget_caps_spend(segmented_page, monkeypatch) -> None:
    tmp, manifest = segmented_page
    htr, out = tmp / "03_htr", tmp / "04_consensus"
    ambiguous_a = ["eine Sache", "andere Sache", "dritte Sache"]
    ambiguous_b = ["ein Ding", "anderes Ding", "drittes Ding"]
    transcribe.transcribe_page(manifest, htr, ["kraken", "vlm"],
                               _engine_cfg(ambiguous_a, ambiguous_b))

    CountingEngine.calls = 0
    monkeypatch.setattr(transcribe, "build_engine",
                        lambda kind, cfg: CountingEngine({**cfg, "source": ["x"] * 10}))
    transcribe.adjudicate_page(
        manifest, htr, out,
        cfg={"engines": ["kraken", "vlm"], "api": {"type": "counting"}, "tiebreak_budget": 2})

    assert CountingEngine.calls == 2


# --- ingest: closing the loop ---------------------------------------------


def consensus_fixture() -> dict:
    lines = [
        ("Nach der Badstube gab es sofort das Abendessen", 0.99),
        ("20 Werst von uns", 0.80),
        ("manch spassige Geschichte", 0.40),
    ]
    return {
        "page": "p0001",
        "lines": [{"index": i, "text": t, "confidence": c, "errors": [], "decisions": []}
                  for i, (t, c) in enumerate(lines)],
        "review_items": [],
    }


def test_choose_and_edit_and_unsure_each_land_correctly() -> None:
    consensus = consensus_fixture()
    result = ingest.apply_answers(consensus, {
        "p0001:1": {"action": "choose", "text": "20 Werst von uns", "from": "kraken"},
        "p0001:2": {"action": "unsure", "text": ""},
    })

    assert result.confirmed == 1
    assert result.unsure == 1
    assert result.untouched == 1, "the unanimous line should count as already agreed"
    assert consensus["unverified_lines"] == [2]


def test_an_edit_is_recorded_as_a_change() -> None:
    consensus = consensus_fixture()
    result = ingest.apply_answers(consensus, {
        "p0001:1": {"action": "edit", "text": "20 Werst von uns lag"},
    })
    assert result.edited == 1
    assert result.changed_lines == [1]
    assert consensus["lines"][1]["verified"] is True


def test_unsure_lines_are_marked_not_dropped() -> None:
    """A visible gap can be returned to. A silent one reads fine and is wrong."""
    consensus = consensus_fixture()
    ingest.apply_answers(consensus, {"p0001:2": {"action": "unsure", "text": ""}})
    text = ingest.diplomatic_text(consensus)

    assert len(text.splitlines()) == 3, "a line was dropped"
    assert "[unverified]" in text.splitlines()[2]


def test_unanswered_queued_lines_are_warned_about() -> None:
    """Stopping half-way through a review must not silently promote the rest."""
    consensus = consensus_fixture()
    result = ingest.apply_answers(consensus, {})
    assert any("line 1" in w for w in result.warnings)
    assert 1 in consensus["unverified_lines"]


def test_training_pairs_exclude_anything_unverified() -> None:
    """A guess in the training set teaches the guess."""
    consensus = consensus_fixture()
    ingest.apply_answers(consensus, {
        "p0001:1": {"action": "choose", "text": "20 Werst von uns", "from": "kraken"},
        "p0001:2": {"action": "unsure", "text": ""},
    })
    pairs = ingest.training_pairs(consensus, Path("data/02_layout"))

    assert {p["line"] for p in pairs} == {0, 1}
    assert {p["source"] for p in pairs} == {"unanimous", "human"}


def test_ingest_writes_verified_text_and_ground_truth(tmp_path: Path) -> None:
    consensus_dir = tmp_path / "04_consensus"
    consensus_dir.mkdir()
    (consensus_dir / "p0001.json").write_text(
        json.dumps(consensus_fixture()), encoding="utf-8")

    answers = tmp_path / "review.json"
    answers.write_text(json.dumps({
        "page": "p0001",
        "answers": {
            "p0001:1": {"action": "choose", "text": "20 Werst von uns", "from": "kraken"},
            "p0001:2": {"action": "choose", "text": "manch spassige Geschichte", "from": "kraken"},
        },
    }), encoding="utf-8")

    result = ingest.ingest_review(
        answers, consensus_dir, tmp_path / "05_verified",
        tmp_path / "groundtruth", tmp_path / "02_layout")

    verified = (tmp_path / "05_verified" / "p0001.txt").read_text(encoding="utf-8")
    assert "Werst" in verified and "spassige" in verified
    assert result.confirmed == 2

    pages, lines = ingest.count_groundtruth(tmp_path / "groundtruth")
    assert (pages, lines) == (1, 3)


def test_verified_text_is_not_silently_overwritten(tmp_path: Path) -> None:
    """Measured in a relative's attention, not GPU hours. Overwriting is loud."""
    consensus_dir = tmp_path / "04_consensus"
    consensus_dir.mkdir()
    (consensus_dir / "p0001.json").write_text(json.dumps(consensus_fixture()), encoding="utf-8")
    verified = tmp_path / "05_verified"
    verified.mkdir()
    (verified / "p0001.txt").write_text("something a human already confirmed\n", encoding="utf-8")

    answers = tmp_path / "review.json"
    answers.write_text(json.dumps({"page": "p0001", "answers": {}}), encoding="utf-8")

    with pytest.raises(FileExistsError, match="--force"):
        ingest.ingest_review(answers, consensus_dir, verified,
                             tmp_path / "groundtruth", tmp_path / "02_layout")

    ingest.ingest_review(answers, consensus_dir, verified, tmp_path / "groundtruth",
                         tmp_path / "02_layout", force=True)
    assert "Badstube" in (verified / "p0001.txt").read_text(encoding="utf-8")


def test_a_review_file_for_an_unknown_page_says_so(tmp_path: Path) -> None:
    answers = tmp_path / "review.json"
    answers.write_text(json.dumps({"page": "p9999", "answers": {}}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="p9999"):
        ingest.ingest_review(answers, tmp_path / "04_consensus", tmp_path / "v",
                             tmp_path / "g", tmp_path / "l")


def test_a_file_that_is_not_a_review_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "notes.json"
    path.write_text(json.dumps({"something": "else"}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a review file"):
        ingest.load_answers(path)
