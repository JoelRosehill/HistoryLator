"""The Windows setup file.

It cannot be executed here, so these check the things that went wrong while it
was being written. Every one of them is a bug that was in the file at some
point and produced no error message on Windows, only silence and a half-built
folder.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SETUP = ROOT / "setup.bat"
START = ROOT / "start.bat"


def text() -> str:
    return SETUP.read_bytes().decode("ascii")


def test_both_files_exist_and_are_batch_files() -> None:
    assert SETUP.is_file() and START.is_file()
    assert "setup.bat" in START.read_bytes().decode("ascii")


@pytest.mark.parametrize("path", [SETUP, START])
def test_line_endings_are_windows(path: Path) -> None:
    """A batch file with Unix endings fails on Windows in ways that read as
    nonsense: labels are not found and `goto` jumps nowhere."""
    raw = path.read_bytes()
    assert b"\r\n" in raw
    assert not re.search(rb"(?<!\r)\n", raw), "some lines have Unix endings"


@pytest.mark.parametrize("path", [SETUP, START])
def test_nothing_but_plain_ascii(path: Path) -> None:
    """The console on a Windows machine is rarely UTF-8, and anything outside
    ASCII comes out as rubbish in the one place somebody is reading for help."""
    path.read_bytes().decode("ascii")


def test_no_doubled_backslashes() -> None:
    """Writing this file through a shell doubled every path separator once."""
    assert "\\\\" not in text()


def test_output_is_never_captured_with_a_for_loop() -> None:
    """The bug that cost the most here.

    `for /f ... in ('command')` ends its command at the first single quote or
    bracket inside it, and a Python one-liner is full of both. Two of them
    silently produced nothing: the version came out blank, and the check for
    whether anything needed installing compared two empty strings and decided
    the answer was no. Output is redirected to a file and read back instead.
    """
    assert "for /f" not in text(), "a for loop is capturing output again"
    assert "set /p" in text(), "nothing is reading a captured value back"


def test_a_failed_check_installs_rather_than_skipping() -> None:
    """When the hash cannot be worked out, installing needlessly costs a
    minute and skipping leaves a half-built folder that fails later with
    nothing pointing back to here."""
    assert "if not defined NOW" in text()


def test_every_way_out_pauses_first() -> None:
    """Double-clicked, the window closes the moment the script ends. Without a
    pause the error is on screen for a few milliseconds."""
    body = text()
    for label in (":fail", ":done") if ":done" in body else (":fail",):
        tail = body[body.index(label):]
        assert "pause" in tail.split("exit /b")[0], f"{label} does not wait"
    assert body.count("pause") >= 2


def test_it_checks_the_python_version_rather_than_just_finding_one() -> None:
    """`python` on Windows is often a stub from the Microsoft Store that opens
    the Store instead of running anything, and it is on PATH by default."""
    assert "version_info>=(3,10)" in text()
    assert "py -3" in text(), "the launcher that ships with Python is not tried"


def test_the_python_it_runs_is_valid_python() -> None:
    """The one-liners are quoted through a batch file, a shell and Python, so
    they are run here to be sure they survived it."""
    import subprocess

    for snippet in re.findall(r'-c "([^"]+)"', text()):
        result = subprocess.run([sys.executable, "-c", snippet],
                                capture_output=True, text=True, cwd=ROOT)
        assert result.returncode == 0, f"{snippet!r} failed: {result.stderr[:200]}"


def test_it_says_what_to_do_when_python_is_missing() -> None:
    body = text()
    assert "python.org/downloads" in body
    assert "Add python.exe to PATH" in body, "the tickbox everyone misses is not mentioned"


def test_it_warns_about_the_firewall_prompt() -> None:
    """The prompt appears the first time it binds, and answering it wrongly is
    exactly what stops a phone reaching it."""
    body = text().lower()
    assert "firewall" in body
    assert "private" in body
