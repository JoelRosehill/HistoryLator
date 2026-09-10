"""Cheap remote tiebreaker, called only on lines the local engines dispute.

The economics are what make this viable. Around 5,000 lines at a disagreement
rate of 10-15% is roughly 600 line crops; at 384 image tokens each and
V4-Flash pricing that is a few cents for the whole book.

DeepSeek's vision endpoint caps images at 384 tokens, which is far too coarse
for a page and entirely adequate for one cropped line. That cap is precisely why
this engine is only ever handed single lines.
"""

from __future__ import annotations

import base64
import logging
import os
import time

import numpy as np

from ..config import glossary
from ..models import (
    DEEPSEEK_BASE_URL, DEEPSEEK_KEY_ENV, DEEPSEEK_MODEL, DEEPSEEK_THINKING,
    warn_if_rejected,
)
from .base import BatchMixin, LineReading, transcription_prompt
from .vlm_engine import clean_generative_output

log = logging.getLogger(__name__)


class ApiEngine(BatchMixin):
    name = "api"

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.model = cfg.get("model", DEEPSEEK_MODEL)
        self.base_url = cfg.get("base_url", DEEPSEEK_BASE_URL)
        self.key_env = cfg.get("api_key_env", DEEPSEEK_KEY_ENV)
        rejected = warn_if_rejected(self.model)
        if rejected:
            log.warning("%s", rejected)
        self.prompt = transcription_prompt(sorted(glossary().protected))
        self.calls = 0
        self._client = None

    @property
    def available(self) -> bool:
        """Whether a key is present. Absence is normal, not an error."""
        return bool(os.environ.get(self.key_env))

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            key = os.environ.get(self.key_env)
            if not key:
                raise RuntimeError(
                    f"{self.key_env} is not set; the tiebreaker cannot run. "
                    "Adjudication will fall back to local engines only."
                )
            self._client = OpenAI(base_url=self.base_url, api_key=key)
        return self._client

    def read_line(self, crop: np.ndarray, retries: int = 3) -> LineReading:
        import cv2

        ok, buffer = cv2.imencode(".png", crop)
        if not ok:
            return LineReading(self.name, "", error="could not encode crop")
        payload = base64.b64encode(buffer.tobytes()).decode("ascii")

        for attempt in range(retries):
            try:
                response = self._get_client().chat.completions.create(
                    model=self.model,
                    temperature=0.0,
                    max_tokens=self.cfg.get("max_tokens", 512),
                    extra_body={"thinking": {
                        "type": "enabled" if DEEPSEEK_THINKING else "disabled"}},
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": self.prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{payload}"},
                                },
                            ],
                        }
                    ],
                )
                self.calls += 1
                text = (response.choices[0].message.content or "").strip()
                return LineReading(self.name, clean_generative_output(text))
            except Exception as exc:
                if attempt == retries - 1:
                    return LineReading(self.name, "", error=f"{type(exc).__name__}: {exc}")
                time.sleep(2 ** attempt)
        return LineReading(self.name, "", error="unreachable")
