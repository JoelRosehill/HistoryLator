"""An engine that replays recorded output instead of running a model.

Two uses. It makes the adjudication logic testable without a GPU, which is most
of the value: alignment, consensus and the normalization guard are pure text
processing and deserve tests that run in milliseconds. And it lets a real run be
captured once and re-adjudicated many times while the voting rules are tuned,
without paying for inference again.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .base import BatchMixin, LineReading


class ReplayEngine(BatchMixin):
    """Serves readings from a JSON file, in order.

    The file maps an engine name to a list of line strings:

        {"kraken": ["Unsre Mutter schickt mich her,", ...],
         "vlm":    ["Unsre Mutter schickt mich her,", ...]}
    """

    def __init__(self, cfg: dict) -> None:
        self.name = cfg.get("as_engine", "replay")
        self.confidence = float(cfg.get("confidence", 0.9))
        source = cfg.get("source")

        if isinstance(source, (str, Path)):
            data = json.loads(Path(source).read_text(encoding="utf-8"))
            self.lines: list[str] = data[self.name]
        elif isinstance(source, list):
            self.lines = list(source)
        else:
            raise ValueError("replay engine needs source: a path or a list of lines")
        self.cursor = 0

    def read_line(self, crop: np.ndarray) -> LineReading:
        if self.cursor >= len(self.lines):
            return LineReading(self.name, "", error="replay exhausted")
        text = self.lines[self.cursor]
        self.cursor += 1
        return LineReading(self.name, text, confidence=self.confidence)

    def reset(self) -> None:
        self.cursor = 0
