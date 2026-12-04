"""LLM adapters plus the failure handling every agent call goes through."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Protocol


class LLM(Protocol):
    def __call__(self, prompt: str) -> str: ...


class LLMError(RuntimeError):
    """Raised after retries are exhausted. Carries every attempt's failure reason."""

    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


def call_json(
    llm: LLM,
    prompt: str,
    required: set[str],
    retries: int = 2,
    timeout_s: float = 30.0,
    backoff_s: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Call `llm`, parse a JSON object, check `required` keys. Retries on timeout, bad JSON,
    or missing keys, feeding the failure reason back into the next attempt."""
    reasons: list[str] = []
    for attempt in range(retries + 1):
        full = prompt if not reasons else f"{prompt}\n\nYour last answer failed: {reasons[-1]}. Fix it."
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                raw = pool.submit(llm, full).result(timeout=timeout_s)
            data = json.loads(_strip_fences(raw))
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")  # noqa: TRY004 - caught below, fed back as retry reason
            missing = required - data.keys()
            if missing:
                raise ValueError(f"missing keys {sorted(missing)}")
            return data
        except FutureTimeout:
            reasons.append(f"attempt {attempt + 1}: timed out after {timeout_s}s")
        except (ValueError, json.JSONDecodeError) as e:
            reasons.append(f"attempt {attempt + 1}: {e}")
        if attempt < retries:
            sleep(backoff_s * 2**attempt)
    raise LLMError(reasons)


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


class AnthropicLLM:
    def __init__(self, model: str = "claude-sonnet-5-5", max_tokens: int = 1024):
        import anthropic  # optional dep

        self._client = anthropic.Anthropic()
        self.model, self.max_tokens = model, max_tokens

    def __call__(self, prompt: str) -> str:
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text
