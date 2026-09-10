"""Hardware profiles and the preflight check.

The point of this module is to fail before a long run rather than during one,
so the tests are about whether it predicts the right failure for a given card.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from historylator.hardware import Gpu, check, largest_model_gb  # noqa: E402


def load(name: str) -> dict:
    return yaml.safe_load((ROOT / "config" / name).read_text(encoding="utf-8"))


TURING = Gpu("NVIDIA GeForce RTX 2080 Ti", 11.0, (7, 5))
PASCAL = Gpu("NVIDIA GeForce GTX 1080 Ti", 11.0, (6, 1))
AMPERE = Gpu("NVIDIA GeForce RTX 3090", 24.0, (8, 6))


def report_for(gpu: Gpu | None, config: str):
    with patch("historylator.hardware.detect_gpu", return_value=gpu):
        return check(load(config))


# --- capability detection --------------------------------------------------


@pytest.mark.parametrize("gpu,bf16", [(TURING, False), (PASCAL, False), (AMPERE, True)])
def test_bf16_support_follows_compute_capability(gpu: Gpu, bf16: bool) -> None:
    assert gpu.supports_bf16 is bf16


def test_int4_needs_turing_or_newer() -> None:
    assert TURING.supports_int4_tensor_cores
    assert AMPERE.supports_int4_tensor_cores
    assert not PASCAL.supports_int4_tensor_cores


def test_unknown_capability_assumes_capable() -> None:
    """Guessing 'unsupported' would push a good card onto a slower path."""
    unknown = Gpu("Some GPU", 16.0, None)
    assert unknown.supports_bf16
    assert unknown.supports_int4_tensor_cores


# --- peak VRAM -------------------------------------------------------------


def test_peak_is_the_largest_model_not_the_sum() -> None:
    """Stages run one model at a time and release before the next loads."""
    assert largest_model_gb(load("lite.yaml")) == 6.0
    assert largest_model_gb(load("project.yaml")) == 18.0


# --- the profile matrix ----------------------------------------------------


def test_lite_profile_fits_an_11gb_turing_card() -> None:
    report = report_for(TURING, "lite.yaml")
    assert report.ok, report.problems


def test_full_profile_does_not_fit_11gb_and_says_which_profile_does() -> None:
    report = report_for(TURING, "project.yaml")
    assert not report.ok
    assert any("18.0 GB" in p and "lite.yaml" in p for p in report.problems)


def test_full_profile_fits_a_24gb_card() -> None:
    assert report_for(AMPERE, "project.yaml").ok


# --- the bf16 trap ---------------------------------------------------------


def test_a_turing_card_is_warned_when_the_profile_omits_dtype() -> None:
    """vLLM crashes after loading the weights, with an unhelpful error."""
    report = report_for(TURING, "project.yaml")
    assert any("bfloat16" in p for p in report.problems)


def test_no_bf16_complaint_when_the_profile_already_sets_float16() -> None:
    """A regression: lite mode sets float16 for this card and was flagged anyway."""
    report = report_for(TURING, "lite.yaml")
    assert not any("bfloat16" in p for p in report.problems)
    assert any("already sets" in n for n in report.notes)


def test_kraken_is_not_asked_for_a_dtype() -> None:
    """A regression: kraken loads in-process, never through vLLM.

    Demanding a dtype of it made lite mode permanently fail its own check.
    """
    config = load("lite.yaml")
    kraken = config["htr"]["kraken"]
    assert "base_url" not in kraken
    assert "dtype" not in kraken
    assert report_for(TURING, "lite.yaml").ok


def test_ampere_needs_no_dtype_advice() -> None:
    report = report_for(AMPERE, "project.yaml")
    assert not any("bfloat16" in note for note in report.notes + report.problems)


# --- graceful degradation --------------------------------------------------


def test_no_gpu_is_reported_without_blocking() -> None:
    """Everything through adjudication runs on CPU, so this is not fatal."""
    report = report_for(None, "lite.yaml")
    assert report.ok
    assert any("No NVIDIA GPU" in note for note in report.notes)


def test_pascal_is_told_awq_will_be_slow() -> None:
    report = report_for(PASCAL, "lite.yaml")
    assert any("int4" in note or "GGUF" in note for note in report.notes)


# --- keys stay out of config ----------------------------------------------


@pytest.mark.parametrize("config", ["lite.yaml", "project.yaml"])
def test_no_api_key_is_committed_in_any_profile(config: str) -> None:
    """Config is in git and this repository gets shared with family."""
    text = (ROOT / "config" / config).read_text(encoding="utf-8")
    assert "sk-" not in text
    for section in ("api_key:",):
        assert section not in text, f"{config} carries a literal key"


def test_lite_profile_reads_its_key_from_the_environment(monkeypatch) -> None:
    from historylator.backends import ChatBackend

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-value")
    backend = ChatBackend(load("lite.yaml")["translate"]["draft"])
    assert backend.api_key == "sk-test-value"


def test_a_missing_key_is_an_actionable_error(monkeypatch) -> None:
    from historylator.backends import ChatBackend

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    backend = ChatBackend(load("lite.yaml")["translate"]["draft"])
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY is not set"):
        backend.chat("system", "user", 10)


# --- backend shape follows the declared type -------------------------------


def test_each_profile_gets_the_right_endpoint_shape() -> None:
    """A base model needs raw completion; an instruct model needs chat."""
    from historylator.backends import ChatBackend, CompletionBackend, build_backends

    lite_draft, lite_check = build_backends(load("lite.yaml")["translate"])
    assert isinstance(lite_draft, ChatBackend)
    assert isinstance(lite_check, ChatBackend)

    full_draft, full_check = build_backends(load("project.yaml")["translate"])
    assert isinstance(full_draft, CompletionBackend), "TildeOpen is a base model"
    assert isinstance(full_check, ChatBackend), "EuroLLM is instruction-tuned"
