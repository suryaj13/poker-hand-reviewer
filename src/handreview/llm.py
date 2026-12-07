"""LLM adapters plus the failure handling every agent call goes through."""

from __future__ import annotations

import json
import re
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
    """Call `llm`, parse a JSON object, check `required` keys. Retries on timeout, a provider
    error, bad JSON, or missing keys, feeding the failure reason back into the next attempt."""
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
        except Exception as e:  # noqa: BLE001 - a provider error (HTTP 5xx, dropped connection) is one more failed attempt
            reasons.append(f"attempt {attempt + 1}: {type(e).__name__}: {e}")
        if attempt < retries:
            sleep(backoff_s * 2**attempt)
    raise LLMError(reasons)


_REASONING = re.compile(r"<(thought|think|thinking)>.*?</\1>", re.DOTALL | re.IGNORECASE)


def _strip_fences(text: str) -> str:
    """The JSON part of a reply. Some models write their reasoning first inside <thought> or <think>
    tags, wrap the object in a code fence, or add a sentence around it; all of that is dropped. A
    reasoning block that never closes means the reply was cut off before the answer."""
    text = _REASONING.sub("", text).strip()
    if re.search(r"<(thought|think|thinking)>", text, re.IGNORECASE):
        raise ValueError("the reply was cut off inside the model's reasoning, before any answer")
    if text.startswith("```"):
        text = text.split("\n", 1)[-1] if "\n" in text else text[3:]
        text = text.rsplit("```", 1)[0]
    text = text.strip()
    if not text.startswith("{") and "{" in text and "}" in text:   # a sentence before or after the object
        text = text[text.index("{"):text.rindex("}") + 1]
    return text


class AnthropicLLM:
    def __init__(self, model: str = "claude-sonnet-5-5", max_tokens: int = 1024):
        import anthropic  # optional dep

        self._client = anthropic.Anthropic()
        self.model, self.max_tokens = model, max_tokens

    def complete(self, prompt: str) -> tuple[str, dict]:
        """The reply plus this call's token counts (the tracer uses this; `__call__` drops them)."""
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text, {"prompt_tokens": msg.usage.input_tokens,
                                     "completion_tokens": msg.usage.output_tokens}

    def __call__(self, prompt: str) -> str:
        return self.complete(prompt)[0]


class OpenAICompatLLM:
    """Any OpenAI-compatible chat-completions endpoint, with no SDK: OpenAI, OpenRouter, Groq,
    Gemini's compatibility endpoint, a local Ollama, or a keyless gateway. Retries 429 and 5xx with
    backoff (honouring Retry-After) and keeps a running count of calls and tokens in `usage`."""

    def __init__(self, model: str, base_url: str, api_key: str | None = None, max_tokens: int = 2048,
                 temperature: float = 0.0, timeout_s: float = 60.0, retries: int = 4,
                 sleep: Callable[[float], None] = time.sleep, opener=None):
        import urllib.request

        self.model, self.base_url, self.api_key = model, base_url.rstrip("/"), api_key
        self.max_tokens, self.temperature, self.timeout_s, self.retries = max_tokens, temperature, timeout_s, retries
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "retries": 0}
        self._sleep, self._open, self._request = sleep, opener or urllib.request.urlopen, urllib.request.Request

    def __call__(self, prompt: str) -> str:
        return self.complete(prompt)[0]

    def complete(self, prompt: str) -> tuple[str, dict]:
        """The reply plus this call's token counts."""
        import urllib.error

        body = json.dumps({"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        headers = {"Content-Type": "application/json", "User-Agent": "poker-hand-reviewer"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last = "no attempt made"
        for attempt in range(self.retries + 1):
            try:
                req = self._request(f"{self.base_url}/chat/completions", data=body, headers=headers)
                with self._open(req, timeout=self.timeout_s) as res:
                    data = json.loads(res.read())
                use = data.get("usage") or {}
                self.usage["calls"] += 1
                self.usage["prompt_tokens"] += use.get("prompt_tokens", 0) or 0
                self.usage["completion_tokens"] += use.get("completion_tokens", 0) or 0
                return (data["choices"][0]["message"]["content"] or "",
                        {"prompt_tokens": use.get("prompt_tokens", 0) or 0,
                         "completion_tokens": use.get("completion_tokens", 0) or 0})
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}"
                if e.code not in (408, 429) and e.code < 500:
                    raise RuntimeError(f"{self.model}: {last} {e.read()[:200]!r}") from e
                wait = float(e.headers.get("Retry-After") or 0) if e.headers else 0.0
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as e:
                last, wait = f"{type(e).__name__}: {e}", 0.0
            if attempt < self.retries:
                self.usage["retries"] += 1
                self._sleep(max(wait, 2.0 * 2**attempt))
        raise RuntimeError(f"{self.model}: gave up after {self.retries + 1} attempts ({last})")
