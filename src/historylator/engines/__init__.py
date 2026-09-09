"""Transcription engines.

Three engines with deliberately different failure modes:

    kraken   character-level, no language model, cannot normalise
    vlm      reads degraded script well, but does normalise
    api      cheap tiebreak, called only where the first two disagree

The disagreement between the first two is the signal Stage 4 works from, which
is why they must fail differently. Two engines that share a language model would
agree on the same wrong modern spelling and look confident doing it.
"""

from .base import BatchMixin, Engine, LineReading, load_crops, transcription_prompt

__all__ = [
    "BatchMixin",
    "Engine",
    "LineReading",
    "load_crops",
    "transcription_prompt",
    "build_engine",
]


def build_engine(name: str, cfg: dict):
    """Construct an engine by name, importing only what is needed.

    Imports are deferred because kraken and the API clients are optional extras:
    a machine set up only to run adjudication should not need them installed.
    """
    if name == "kraken":
        from .kraken_engine import KrakenEngine

        return KrakenEngine(cfg)
    if name == "vlm":
        from .vlm_engine import VlmEngine

        return VlmEngine(cfg)
    if name == "api":
        from .api_engine import ApiEngine

        return ApiEngine(cfg)
    if name == "replay":
        from .replay import ReplayEngine

        return ReplayEngine(cfg)
    raise ValueError(f"unknown engine: {name!r}")
