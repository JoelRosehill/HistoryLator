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
import os
import urllib.error
import urllib.request

from .models import (
    DEEPSEEK_MAX_TOKENS, DEEPSEEK_MODEL, DEEPSEEK_THINKING, warn_if_rejected,
)

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 600


def _post(url: str, payload: dict, timeout: int = DEFAULT_TIMEOUT,
          api_key: str = "") -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key and api_key != "none":
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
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
        self.model = cfg.get("model", DEEPSEEK_MODEL)
        rejected = warn_if_rejected(self.model)
        if rejected:
            log.warning("%s", rejected)
        self.temperature = float(cfg.get("temperature", 0.0))
        self.timeout = int(cfg.get("timeout", DEFAULT_TIMEOUT))
        # Read from the environment, never from config. Config is committed to
        # git; an API key put there leaks the moment the repo is shared, and
        # this one is shared with family.
        self.api_key = os.environ.get(cfg.get("api_key_env", ""), "") or cfg.get(
            "api_key", "none"
        )
        self.key_env = cfg.get("api_key_env", "")
        # Reasoning models spend the token budget thinking before they answer.
        # Measured on DeepSeek flash: reasoning burned 2048 tokens and returned
        # an empty answer, while the same call with thinking disabled produced
        # the finished translation in 81. Translation with a glossary and
        # few-shot exemplars does not need deliberation, so it is off unless a
        # profile asks for it. Note that thinking mode also ignores
        # temperature, so leaving it on quietly loses reproducibility too.
        self.thinking = bool(cfg.get("thinking", DEEPSEEK_THINKING))
        self.max_tokens = int(cfg.get("max_tokens", DEEPSEEK_MAX_TOKENS))

    def chat(self, system: str, user: str, max_tokens: int) -> str:
        if self.key_env and self.api_key in ("", "none"):
            raise RuntimeError(
                f"{self.key_env} is not set. Export it, or switch to a local "
                "model in config."
            )
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": max(max_tokens, self.max_tokens),
            "thinking": {"type": "enabled" if self.thinking else "disabled"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        data = _post(f"{self.base_url}/chat/completions", payload, self.timeout,
                     api_key=self.api_key)
        return str(data["choices"][0]["message"]["content"] or "")

    #: Written in Latvian and stated as a translation task, not a completion
    #: one. Asking an instruct model in English to "complete the pattern" made
    #: it echo the German source on short segments, because continuing the
    #: pattern from a one-line DE entry looks like producing another DE entry.
    TRANSLATE_SYSTEM = (
        "Tulko doto vācu tekstu latviski. Izvadi tikai tulkojumu latviešu "
        "valodā, bez komentāriem un bez 'LV:' priekšvārda. Nekad neatkārto "
        "vācu tekstu."
    )

    def complete(self, prompt: str, stops: list[str], max_tokens: int) -> str:
        """Present a few-shot prompt to a chat model and return just the answer.

        Delegates trimming to `validate.strip_completion` rather than
        reimplementing it. The local copy that used to live here had the same
        bug the shared one did: `find` returning zero truncated the answer to
        nothing whenever the model opened with a stop label. Fixing it in one
        place and leaving a duplicate behind meant one path stayed broken and
        silently dropped a translation per page.
        """
        from .validate import strip_completion

        return strip_completion(
            self.chat(self.TRANSLATE_SYSTEM, prompt, max_tokens), stops
        )


def _build_one(cfg: dict):
    """Pick the endpoint shape from the slot's declared type.

    A base model needs a raw completion endpoint; wrapping its few-shot prompt
    in a chat template would surround it with scaffolding it never saw in
    training. An instruction-tuned model is the reverse. The full profile drafts
    with a base model and the lite profile drafts through a chat API, so the
    shape cannot be assumed from the slot.
    """
    kind = (cfg or {}).get("type", "completion")
    if kind == "chat":
        return ChatBackend(cfg)
    return CompletionBackend(cfg)


def build_backends(cfg: dict):
    """The drafting model and the checking model, from config."""
    draft = _build_one(cfg.get("draft", {}))
    check_cfg = cfg.get("check")
    return draft, _build_one(check_cfg) if check_cfg else None


def build_context_judge(cfg: dict):
    """Stage 3's model, if the profile names a separate one.

    Returning None means 'use the same model as stage 2', which is the default
    and works. A different family here is the cheapest real improvement
    available to the loop, because two judges from one family agree with each
    other for reasons that have nothing to do with the translation.
    """
    verify_cfg = (cfg.get("verify") or {}).get("context")
    return _build_one(verify_cfg) if verify_cfg else None
