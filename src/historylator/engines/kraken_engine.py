"""Kraken: the faithful spine of the ensemble.

Kraken transcribes character by character with no language model behind it. That
makes it worse than a vision model at reading damaged script, and better at the
thing this project actually needs: it has no notion of what German ought to look
like, so it cannot quietly replace 'Ausser' with the modern spelling. Where
Kraken is wrong it is visibly wrong.

It also reports per-character confidence, which is what lets Stage 4 localise a
disagreement to the exact characters in dispute.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .base import BatchMixin, LineReading

log = logging.getLogger(__name__)


class KrakenEngine(BatchMixin):
    name = "kraken"

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        # The fine-tuned model replaces the base one as soon as train.py has
        # produced it; until then the generic McCATMuS model does the reading.
        finetuned = Path(cfg.get("finetuned_model", ""))
        base = Path(cfg.get("base_model", ""))
        self.model_path = finetuned if finetuned.exists() else base
        self._model = None

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"no kraken model at {self.model_path}. Download McCATMuS from "
                "https://zenodo.org/records/13788177 into models/"
            )
        self.using_finetuned = self.model_path == finetuned

    def _load(self):
        if self._model is None:
            from kraken.lib import models  # type: ignore

            log.info("loading kraken model %s", self.model_path)
            self._model = models.load_any(str(self.model_path))
        return self._model

    def read_line(self, crop: np.ndarray) -> LineReading:
        try:
            from kraken import rpred  # type: ignore
            from kraken.containers import Segmentation, BaselineLine  # type: ignore
            from PIL import Image
        except ImportError as exc:
            return LineReading(self.name, "", error=f"kraken not installed: {exc}")

        try:
            image = Image.fromarray(crop).convert("L")
            height, width = crop.shape[:2]
            # A pre-cut line crop is handed to kraken as a single full-width
            # baseline, so its own segmenter is bypassed entirely.
            segmentation = Segmentation(
                type="baselines",
                imagename="line",
                text_direction="horizontal-lr",
                script_detection=False,
                lines=[
                    BaselineLine(
                        id="l0",
                        baseline=[[0, height - 1], [width - 1, height - 1]],
                        boundary=[[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                    )
                ],
            )
            records = list(rpred.rpred(self._load(), image, segmentation))
            if not records:
                return LineReading(self.name, "", error="kraken returned no records")

            record = records[0]
            confidences = [float(c) for c in getattr(record, "confidences", [])]
            return LineReading(
                engine=self.name,
                text=str(record).strip(),
                confidence=float(np.mean(confidences)) if confidences else 0.0,
                char_confidence=confidences,
            )
        except Exception as exc:  # a bad line must not stop the page
            return LineReading(self.name, "", error=f"{type(exc).__name__}: {exc}")
