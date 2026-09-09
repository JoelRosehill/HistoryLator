"""Connections to the local models.

Two shapes, because the two models are different kinds of thing. TildeOpen is a
base model and needs a raw completion endpoint: giving it a chat template would
wrap the few-shot prompt in conversation scaffolding it was never trained on.
EuroLLM is instruction-tuned and takes a normal chat call.

Both speak to a local server (llama.cpp, Ollama or vLLM), so nothing here
depends on which runtime is in use, only on the endpoint shape.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 600


def _post(url: str, payload: dict, timeout: int = DEFAULT_TIMEOUT) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        raise RuntimeError(f"{url} returned {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"cannot reach {url}: {exc.reason}. Is the model server running?"
        ) from exc


class CompletionBackend:
    """Raw completion, for base models such as TildeOpen.

    Temperature is zero by default. A memoir translated twice should read the
    same both times, and sampling would also break the back-translation check,
    which assumes the round trip is reproducible.
    """

    def __init__(self, cfg: dict) -> None:
        self.base_url = cfg.get("base_url", "http://localhost:8080").rstrip("/")
        self.model = cfg.get("model", "tildeopen-30b")
        self.temperature = float(cfg.get("temperature", 0.0))
        self.timeout = int(cfg.get("timeout", DEFAULT_TIMEOUT))

    def complete(self, prompt: str, stops: list[str], max_tokens: int) -> str:
        payload = {
            "prompt": prompt,
            "temperature": self.temperature,
            "n_predict": max_tokens,
            "max_tokens": max_tokens,
            "stop": stops,
            "stream": False,
            "model": self.model,
        }
        data = _post(f"{self.base_url}/completion", payload, self.timeout)
        # llama.cpp returns 'content'; OpenAI-compatible servers return choices.
        if "content" in data:
            return str(data["content"])
        if data.get("choices"):
            return str(data["choices"][0].get("text", ""))
        raise RuntimeError(f"unexpected completion response: {list(data)}")

    def chat(self, system: str, user: str, max_tokens: int) -> str:
        """A base model has no chat format, so the roles are flattened.

        Present so a single backend can stand in for both when only one model is
        available; prefer a real instruct model for the critique passes.
        """
        return self.complete(f"{system}\n\n{user}\n\n", stops=["\n\n\n"], max_tokens=max_tokens)


class ChatBackend:
    """OpenAI-compatible chat, for instruction-tuned models such as EuroLLM."""

    def __init__(self, cfg: dict) -> None:
        self.base_url = cfg.get("base_url", "http://localhost:11434/v1").rstrip("/")
        self.model = cfg.get("model", "eurollm-9b-instruct")
        self.temperature = float(cfg.get("temperature", 0.0))
        self.timeout = int(cfg.get("timeout", DEFAULT_TIMEOUT))
        self.api_key = cfg.get("api_key", "none")

    def chat(self, system: str, user: str, max_tokens: int) -> str:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        data = _post(f"{self.base_url}/chat/completions", payload, self.timeout)
        return str(data["choices"][0]["message"]["content"] or "")

    def complete(self, prompt: str, stops: list[str], max_tokens: int) -> str:
        text = self.chat("Complete the pattern. Output only the continuation.", prompt, max_tokens)
        for stop in stops:
            position = text.find(stop)
            if position != -1:
                text = text[:position]
        return text


def build_backends(cfg: dict) -> tuple[CompletionBackend, ChatBackend | None]:
    """The drafting model and the checking model, from config."""
    draft = CompletionBackend(cfg.get("draft", {}))
    check_cfg = cfg.get("check")
    return draft, ChatBackend(check_cfg) if check_cfg else None
