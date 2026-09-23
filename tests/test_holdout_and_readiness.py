"""The guards that stop a run reporting success while producing nothing.

Two failures motivated these, both found by running the pipeline rather than
by reading it. An engine with no model installed returned 35 empty lines and
the run printed "1 page(s) transcribed". And `make doctor`, the check whose
whole job is to catch that before a long run, reported "No problems found"
with no model, no packages and no server.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from historylator import holdout  # noqa: E402
from historylator.hardware import readiness  # noqa: E402


# --- choosing the held-out pages --------------------------------------------

def test_holdout_is_spread_through_the_book() -> None:
    pages = [f"p{i:04d}" for i in range(1, 251)]
    picked = holdout.choose(pages, 5)

    assert len(picked) == 5
    assert picked == sorted(picked)
    # Spread, not clustered: no two within a tenth of the book of each other.
    positions = [pages.index(p) for p in picked]
    assert min(b - a for a, b in zip(positions, positions[1:])) > len(pages) / 10
    # And not the endpapers.
    assert picked[0] != pages[0]
    assert picked[-1] != pages[-1]


def test_holdout_choice_is_deterministic() -> None:
    pages = [f"p{i:04d}" for i in range(1, 120)]
    assert holdout.choose(pages, 5) == holdout.choose(pages, 5)


def test_holdout_handles_fewer_pages_than_asked_for() -> None:
    assert holdout.choose([], 5) == []
    picked = holdout.choose(["p0001", "p0002"], 5)
    assert set(picked) <= {"p0001", "p0002"}


def test_config_named_holdout_wins(tmp_path: Path) -> None:
    cfg = {"train": {"holdout": ["p0060", "p0112"]}}
    pages, reason = holdout.resolve(tmp_path, cfg)
    assert pages == ["p0060", "p0112"]
    assert "config" in reason
    # Nothing written: config is the record.
    assert not holdout.record_path(tmp_path).exists()


def test_holdout_is_chosen_once_and_never_drifts(tmp_path: Path) -> None:
    raw = tmp_path / "00_raw"
    raw.mkdir(parents=True)
    for i in range(1, 41):
        (raw / f"p{i:04d}.jpg").write_bytes(b"x")

    first, reason = holdout.resolve(tmp_path, {})
    assert len(first) == 5
    assert "40 photographed" in reason
    assert holdout.record_path(tmp_path).exists()

    # Twenty more pages arrive. The holdout must not move: a holdout that
    # follows the page count measures nothing across time.
    for i in range(41, 61):
        (raw / f"p{i:04d}.jpg").write_bytes(b"x")
    second, second_reason = holdout.resolve(tmp_path, {})
    assert second == first
    assert "recorded" in second_reason


def test_holdout_refuses_to_choose_from_a_part_photographed_book(tmp_path: Path) -> None:
    raw = tmp_path / "00_raw"
    raw.mkdir(parents=True)
    for i in range(1, 4):
        (raw / f"p{i:04d}.jpg").write_bytes(b"x")

    pages, reason = holdout.resolve(tmp_path, {})
    assert pages == []
    assert "too early" in reason
    assert not holdout.record_path(tmp_path).exists()


# --- the guard that keeps a held-out page out of training -------------------

def _page_fixture(tmp_path: Path, page: str) -> tuple[Path, Path, Path, Path]:
    """The smallest consensus + review pair `ingest_review` will accept."""
    consensus_dir = tmp_path / "04_consensus"
    verified_dir = tmp_path / "05_verified"
    groundtruth = tmp_path / "groundtruth"
    layout_dir = tmp_path / "02_layout"
    (layout_dir / page).mkdir(parents=True)
    consensus_dir.mkdir(parents=True)

    crop = layout_dir / page / "line_000.png"
    import cv2

    cv2.imwrite(str(crop), np.full((32, 200), 240, dtype=np.uint8))
    (layout_dir / page / "lines.json").write_text(json.dumps(
        {"page": page, "lines": [{"index": 0, "file": crop.name}]}), encoding="utf-8")

    (consensus_dir / f"{page}.json").write_text(json.dumps({
        "page": page,
        "lines": [{"index": 0, "text": "Unsre Mutter schickt mich her,",
                   "confidence": 0.99, "errors": [], "decisions": []}],
        "review_items": [],
    }), encoding="utf-8")

    answers = tmp_path / f"{page}-answers.json"
    answers.write_text(json.dumps({"page": page, "answers": {}}), encoding="utf-8")
    return answers, consensus_dir, verified_dir, groundtruth, layout_dir  # type: ignore[return-value]


def test_a_held_out_page_is_verified_but_never_trained_on(tmp_path: Path) -> None:
    from historylator import ingest

    answers, consensus, verified, groundtruth, layout = _page_fixture(tmp_path, "p0060")

    result = ingest.ingest_review(answers, consensus, verified, groundtruth,
                                  layout, held_out=["p0060"])

    # The correction is kept: without it there is nothing to score against.
    assert (verified / "p0060.txt").exists()
    # And withheld from training, which is the whole point.
    assert not (groundtruth / "p0060.lines.json").exists()
    assert any("held-out" in w for w in result.warnings)


def test_an_ordinary_page_still_becomes_training_data(tmp_path: Path) -> None:
    from historylator import ingest

    answers, consensus, verified, groundtruth, layout = _page_fixture(tmp_path, "p0061")
    ingest.ingest_review(answers, consensus, verified, groundtruth, layout,
                         held_out=["p0060"])

    assert (verified / "p0061.txt").exists()
    assert (groundtruth / "p0061.lines.json").exists()


# --- the readiness check ----------------------------------------------------

def test_replay_engines_are_reported_as_a_problem() -> None:
    cfg = {"htr": {"engines": ["kraken", "vlm"],
                   "kraken": {"type": "replay", "source": "fixtures/x.json"},
                   "vlm": {"type": "replay", "source": "fixtures/x.json"}}}
    _, problems = readiness(cfg)

    # A replay engine returns a fixture whatever the photograph shows. A book
    # configured this way transcribes perfectly and means nothing, which is
    # exactly how an end-to-end run passed without ever reading handwriting.
    assert len(problems) == 2
    assert all("replay" in p for p in problems)


def test_a_missing_kraken_model_is_a_problem() -> None:
    cfg = {"htr": {"engines": ["kraken"],
                   "kraken": {"base_model": "models/not-here.mlmodel"}}}
    _, problems = readiness(cfg)
    assert any("no kraken model" in p for p in problems)


def test_an_unreachable_vision_server_is_a_problem() -> None:
    cfg = {"htr": {"engines": ["vlm"],
                   "vlm": {"base_url": "http://127.0.0.1:9"}}}
    _, problems = readiness(cfg)
    assert any("nothing is answering" in p for p in problems)


def test_a_missing_translation_key_is_a_problem(monkeypatch) -> None:
    monkeypatch.delenv("NOT_SET_ANYWHERE", raising=False)
    cfg = {"translate": {"draft": {"api_key_env": "NOT_SET_ANYWHERE"}}}
    _, problems = readiness(cfg)
    assert any("NOT_SET_ANYWHERE" in p for p in problems)


def test_a_missing_tiebreak_key_is_only_a_note(monkeypatch) -> None:
    # Losing the tiebreaker costs resolution on disputed lines, which is a
    # degraded run, not a broken one. It must not block a whole book.
    monkeypatch.delenv("NOT_SET_ANYWHERE", raising=False)
    cfg = {"htr": {"engines": ["api"], "api": {"api_key_env": "NOT_SET_ANYWHERE"}}}
    notes, problems = readiness(cfg)
    assert problems == []
    assert any("NOT_SET_ANYWHERE" in n for n in notes)


# --- an engine that reads nothing is not an engine that agrees --------------

def _one_page(tmp_path: Path, lines: int = 3) -> Path:
    import cv2

    page_dir = tmp_path / "02_layout" / "p0001"
    page_dir.mkdir(parents=True)
    manifest = {"page": "p0001", "lines": []}
    for index in range(lines):
        name = f"line_{index:03d}.png"
        cv2.imwrite(str(page_dir / name), np.full((32, 200), 240, dtype=np.uint8))
        manifest["lines"].append({"index": index, "file": name})
    (page_dir / "lines.json").write_text(json.dumps(manifest), encoding="utf-8")
    return page_dir / "lines.json"


def test_an_engine_that_returns_only_blanks_is_treated_as_unavailable(
        tmp_path: Path) -> None:
    from historylator.transcribe import transcribe_page

    manifest = _one_page(tmp_path, lines=3)
    htr_dir = tmp_path / "03_htr"
    cfg = {"vlm": {"type": "replay", "source": ["", "", ""]}}

    readings = transcribe_page(manifest, htr_dir, ["vlm"], cfg)

    # Not recorded as a reading. Before this, three empty strings counted as
    # "3 lines read", the page carried on through adjudication, and the run
    # reported success over a blank page.
    assert readings.readings == {}
    assert any("read no text at all" in e for e in readings.errors)
    # And not cached, or the next run would reuse the emptiness and never retry.
    assert not (htr_dir / "p0001" / "vlm.json").exists()


def test_a_partly_blank_page_is_still_kept(tmp_path: Path) -> None:
    from historylator.transcribe import transcribe_page

    manifest = _one_page(tmp_path, lines=3)
    cfg = {"vlm": {"type": "replay", "source": ["", "Unsre Mutter", ""]}}

    readings = transcribe_page(manifest, tmp_path / "03_htr", ["vlm"], cfg)

    # One blank line is an unreadable line, not a broken engine.
    assert readings.readings["vlm"][1] == "Unsre Mutter"


def test_htr_exits_nonzero_when_no_engine_could_read(tmp_path: Path, capsys) -> None:
    from historylator.cli import main

    _one_page(tmp_path, lines=2)
    config = tmp_path / "blank.yaml"
    config.write_text(
        "htr:\n"
        "  engines: [vlm]\n"
        "  vlm:\n"
        "    type: replay\n"
        "    source: []\n", encoding="utf-8")

    import os

    from historylator.config import project

    os.environ["HISTORYLATOR_CONFIG"] = str(config)
    project.cache_clear()
    try:
        code = main(["htr", "-i", str(tmp_path / "02_layout"),
                     "-o", str(tmp_path / "03_htr")])
    finally:
        del os.environ["HISTORYLATOR_CONFIG"]
        project.cache_clear()

    # Exiting 0 here is what let a run with no models installed look like a
    # successful transcription of a whole book.
    assert code == 1
    assert "could not be read by any engine" in capsys.readouterr().err


def test_cli_ingest_resolves_the_holdout_where_the_files_actually_are(
        tmp_path: Path, capsys) -> None:
    """A regression, and the reason this guard is tested at CLI level too.

    The holdout was resolved from the default data root rather than from the
    paths the command was given, so an ingest with explicit paths looked for
    the holdout in the wrong book, found none, and wrote training pairs for a
    page that was supposed to be protected. It printed nothing unusual while
    doing it, which is the one way a guard like this must never fail.
    """
    from historylator.cli import main

    raw = tmp_path / "00_raw"
    raw.mkdir(parents=True)
    for i in range(1, 41):
        (raw / f"p{i:04d}.jpg").write_bytes(b"x")

    from historylator import holdout as holdout_module

    held, _ = holdout_module.resolve(tmp_path, {})
    page = held[0]

    answers, consensus, verified, groundtruth, layout = _page_fixture(tmp_path, page)

    code = main(["ingest", str(answers),
                 "--consensus", str(consensus), "--output", str(verified),
                 "--layout", str(layout), "--groundtruth", str(groundtruth)])

    assert code == 0
    assert (verified / f"{page}.txt").exists()
    assert not (groundtruth / f"{page}.lines.json").exists()
    assert "held out" in capsys.readouterr().out
