"""Local vision-language model, served by vLLM over an OpenAI-compatible API.

This engine is the ensemble's counterweight to Kraken: far better at reading
faint, crossed-out or damaged script, and far more likely to hand back fluent
modern German that was never on the page. Both properties are wanted. The
disagreement between this engine and Kraken is the signal Stage 4 works from.

Runs at temperature zero. Sampling would make the same line read differently on
a re-run, which destroys the ability to compare engines at all.
"""

from __future__ import annotations

import base64
import logging

import numpy as np

from ..config import glossary
from .base import BatchMixin, LineReading, transcription_prompt

log = logging.getLogger(__name__)


class VlmEngine(BatchMixin):
    name = "vlm"

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.model = cfg.get("model", "Qwen/Qwen3-VL-30B-A3B-Instruct-AWQ")
        self.base_url = cfg.get("base_url", "http://localhost:8000/v1")
        self.prompt = transcription_prompt(sorted(glossary().protected))
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            # vLLM ignores the key but the client requires one.
            self._client = OpenAI(base_url=self.base_url, api_key=self.cfg.get("api_key", "none"))
        return self._client

    @staticmethod
    def _encode(crop: np.ndarray) -> str:
        import cv2

        ok, buffer = cv2.imencode(".png", crop)
        if not ok:
            raise ValueError("could not encode line crop")
        return base64.b64encode(buffer.tobytes()).decode("ascii")

    def read_line(self, crop: np.ndarray) -> LineReading:
        try:
            response = self._get_client().chat.completions.create(
                model=self.model,
                temperature=0.0,
                max_tokens=self.cfg.get("max_tokens", 256),
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self.prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{self._encode(crop)}"
                                },
                            },
                        ],
                    }
                ],
            )
            text = (response.choices[0].message.content or "").strip()
            return LineReading(self.name, clean_generative_output(text), confidence=0.0)
        except Exception as exc:
            return LineReading(self.name, "", error=f"{type(exc).__name__}: {exc}")


def clean_generative_output(text: str) -> str:
    """Strip the scaffolding a chat model adds around the answer.

    Models wrap transcriptions in quotes, prefix them with 'Transcription:', or
    add a sentence of commentary however firmly the prompt forbids it. Left in,
    that punctuation reaches the aligner as real characters and manufactures
    disagreements that are purely formatting.
    """
    text = text.strip()
    for prefix in (
        "transcription:", "transcript:", "text:", "line:",
        "the line reads:", "the text reads:", "here is the transcription:",
    ):
        if text.lower().startswith(prefix):
            text = text[len(prefix):].strip()

    # Only strip quotes that wrap the whole line; the writer uses them too.
    for opening, closing in (('"', '"'), ("'", "'"), ("„", "“"), ("«", "»")):
        if len(text) > 1 and text.startswith(opening) and text.endswith(closing):
            text = text[1:-1].strip()

    # Keep the first line: anything after is commentary, not transcription.
    return text.split("\n")[0].strip()
