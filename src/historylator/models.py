"""The model choices, decided by measurement and fixed here.

One place, so that a profile cannot drift onto a worse model by accident and
nobody has to remember which variant won. Config may still override any of
these; it simply does not have to, and the defaults are the benchmarked ones.

Everything below was measured on page 54 and written up in
`docs/deepseek-benchmark.md`.
"""

from __future__ import annotations

#: DeepSeek's model for every role in this pipeline, translation and vision
#: alike. Benchmarked against deepseek-v4-pro and against the separate
#: deepseek-v4-flash-vision-exp endpoint, and better than both.
#:
#: Translation, ten paragraphs of page 54, reasoning disabled:
#:     flash  708 output tokens, 18s, 0 terms dropped
#:     pro   1874 output tokens, 42s, 5 terms dropped
#: Pro's drops were not mistranslations. It translated a *context* paragraph
#: instead of the target one, fluently and accurately, about the wrong text.
#:
#: Vision, five handwritten line crops from page 54:
#:     flash                        21.8% mean CER
#:     deepseek-v4-flash-vision-exp 29.6% mean CER
#: Pro cannot do vision at all; it declines the image.
DEEPSEEK_MODEL = "deepseek-flash"

#: Reasoning is off for every call, and this is not a tuning preference.
#:
#: Both DeepSeek models default to thinking with effort `high`. On one
#: translation call that burned 2048 output tokens and returned an *empty*
#: answer, because the whole budget went to `reasoning_content` before any
#: `content` was emitted. The same call with thinking disabled finished in 81
#: tokens. Reasoning also silently disables `temperature`, so a pipeline that
#: sets temperature zero for reproducibility does not get it while thinking is
#: on. For translation against a glossary there is nothing to deliberate about.
DEEPSEEK_THINKING = False

#: Large enough that an answer is never truncated, which costs nothing when
#: reasoning is off: the observed completions are well under a hundred tokens.
DEEPSEEK_MAX_TOKENS = 4096

DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEEPSEEK_KEY_ENV = "DEEPSEEK_API_KEY"

#: Models measured and rejected, so a future edit does not rediscover them.
REJECTED = {
    "deepseek-v4-pro": "translates context paragraphs instead of the target; "
                       "2.4x slower; cannot read images",
    "deepseek-v4-flash-vision-exp": "29.6% CER against flash's 21.8% on the "
                                    "same handwritten lines",
    "deepseek-chat": "an alias that currently resolves to deepseek-flash; "
                     "name the model directly rather than trusting the alias",
}


def deepseek_defaults(**overrides) -> dict:
    """Config for a DeepSeek slot, with the benchmarked settings already set."""
    settings = {
        "type": "chat",
        "model": DEEPSEEK_MODEL,
        "base_url": DEEPSEEK_BASE_URL,
        "api_key_env": DEEPSEEK_KEY_ENV,
        "thinking": DEEPSEEK_THINKING,
        "max_tokens": DEEPSEEK_MAX_TOKENS,
        "temperature": 0.0,
        "vram_gb": 0,
    }
    settings.update(overrides)
    return settings


def warn_if_rejected(model: str) -> str | None:
    """Why this model lost, if it is one that was measured and rejected."""
    reason = REJECTED.get(model)
    return f"{model} was benchmarked and rejected: {reason}" if reason else None
