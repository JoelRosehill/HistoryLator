"""The pinned model choice and the tiebreak hallucination guard.

Both encode measurements from docs/deepseek-benchmark.md. The tests exist so a
future edit cannot quietly undo a decision that cost real API calls to make.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from historylator.models import (  # noqa: E402
    DEEPSEEK_MAX_TOKENS, DEEPSEEK_MODEL, DEEPSEEK_THINKING, REJECTED,
    deepseek_defaults, warn_if_rejected,
)
from historylator.transcribe import tiebreak_is_plausible  # noqa: E402


def test_the_benchmarked_winner_is_pinned() -> None:
    assert DEEPSEEK_MODEL == "deepseek-flash"


def test_reasoning_is_off() -> None:
    """Not a preference. Reasoning returned an empty answer inside the budget."""
    assert DEEPSEEK_THINKING is False
    assert deepseek_defaults()["thinking"] is False


def test_token_budget_clears_the_reasoning_trap() -> None:
    """1024 was below the reasoning budget, so translations came back empty."""
    assert DEEPSEEK_MAX_TOKENS >= 4096


@pytest.mark.parametrize(
    "model", ["deepseek-v4-pro", "deepseek-v4-flash-vision-exp", "deepseek-chat"]
)
def test_rejected_models_carry_their_reason(model: str) -> None:
    warning = warn_if_rejected(model)
    assert warning and REJECTED[model] in warning


def test_the_pinned_model_is_not_itself_rejected() -> None:
    assert warn_if_rejected(DEEPSEEK_MODEL) is None


@pytest.mark.parametrize("config", ["lite.yaml", "project.yaml"])
def test_no_profile_uses_a_rejected_model(config: str) -> None:
    """Including the vision slot: plain flash beat the dedicated vision model."""
    text = (ROOT / "config" / config).read_text(encoding="utf-8")
    for model in REJECTED:
        assert f"model: {model}" not in text, f"{config} still uses {model}"


def test_defaults_can_still_be_overridden() -> None:
    assert deepseek_defaults(model="something-else")["model"] == "something-else"


# --- the tiebreak guard ----------------------------------------------------

TRUTH = "Zur Strafe für diese Neckerei musste er die kleine"
LOCAL = [TRUTH, "Zur Strafe für diese Neckerei musste er die kleinen"]


def test_an_accurate_remote_reading_is_counted() -> None:
    assert tiebreak_is_plausible(TRUTH, LOCAL)


def test_a_poor_but_honest_reading_is_still_counted() -> None:
    """36% CER is bad and still tracking the ink. A tiebreaker exists to disagree."""
    assert tiebreak_is_plausible("Zur Strafe für diese Nickerei muste er die kleine", LOCAL)


def test_the_measured_hallucination_is_discarded() -> None:
    """The real line 4 output: fluent German sharing almost nothing with the ink."""
    assert not tiebreak_is_plausible(
        "zu Strafe für übertretene [?] wieder Roßkchen mir", LOCAL
    )


def test_an_unrelated_sentence_is_discarded() -> None:
    assert not tiebreak_is_plausible("Der Hund lief über die Wiese und bellte laut", LOCAL)


def test_empty_and_missing_input_are_discarded() -> None:
    assert not tiebreak_is_plausible("", LOCAL)
    assert not tiebreak_is_plausible(TRUTH, [])
    assert not tiebreak_is_plausible(TRUTH, ["", "  "])


def test_matching_either_local_engine_is_enough() -> None:
    """The engines disagree by definition here; agreeing with one is the point."""
    assert tiebreak_is_plausible(
        "Sie sassen auf der Wiese",
        ["etwas ganz anderes hier", "Sie sassen auf der Wiese"],
    )
