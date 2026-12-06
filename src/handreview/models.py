"""Model selection: one `provider:model` string picks the adapter, the endpoint and the key.

    anthropic:claude-sonnet-5-5
    openrouter:meta-llama/llama-3.3-70b-instruct:free
    groq:llama-3.3-70b-versatile
    llm7:gpt-4.1-nano-2025-04-14          (no key)
    ollama:qwen2.5:7b                     (local, no key)
    custom:my-model                       (HANDREVIEW_BASE_URL / HANDREVIEW_API_KEY)

Everything except Anthropic speaks the OpenAI chat-completions protocol, so adding a provider is one
row in PROVIDERS.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

from .llm import LLM, AnthropicLLM, OpenAICompatLLM


@dataclass(frozen=True)
class Provider:
    base_url: str
    key_env: str | None  # None = no key needed
    note: str
    keyless_token: str | None = None  # sent as the bearer token when the gateway wants a placeholder


PROVIDERS: dict[str, Provider] = {
    "openai": Provider("https://api.openai.com/v1", "OPENAI_API_KEY", "paid"),
    "openrouter": Provider("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
                           "one key for many models; ids ending in :free cost nothing but are capped per day"),
    "groq": Provider("https://api.groq.com/openai/v1", "GROQ_API_KEY", "free tier with a key"),
    "gemini": Provider("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY",
                       "free tier with a key"),
    "llm7": Provider("https://api.llm7.io/v1", None, "keyless gateway, shared anonymous rate limit",
                     keyless_token="unused"),
    "ollama": Provider("http://localhost:11434/v1", None, "local models"),
}


def split(spec: str) -> tuple[str, str]:
    provider, sep, model = spec.partition(":")
    if not sep or not model:
        raise ValueError(f"model spec {spec!r} should look like provider:model")
    return provider, model


def _endpoint(provider: str) -> tuple[str, str | None]:
    if provider == "custom":
        base = os.environ.get("HANDREVIEW_BASE_URL")
        if not base:
            raise ValueError("custom: set HANDREVIEW_BASE_URL (and HANDREVIEW_API_KEY if it needs one)")
        return base, os.environ.get("HANDREVIEW_API_KEY")
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; known: anthropic, custom, {', '.join(PROVIDERS)}")
    p = PROVIDERS[provider]
    if p.key_env is None:
        return p.base_url, p.keyless_token
    key = os.environ.get(p.key_env)
    if not key:
        raise ValueError(f"{provider}: set {p.key_env}")
    return p.base_url, key


def resolve(spec: str, **kw) -> LLM:
    """Build the LLM for a `provider:model` spec. Keys come from the environment."""
    provider, model = split(spec)
    if provider == "anthropic":
        return AnthropicLLM(model)
    base, key = _endpoint(provider)
    return OpenAICompatLLM(model, base, key, **kw)


def list_models(provider: str, timeout_s: float = 30.0, opener=None) -> list[str]:
    """Model ids the provider's /models endpoint reports."""
    import urllib.request

    base, key = _endpoint(provider)
    req = urllib.request.Request(f"{base.rstrip('/')}/models", headers={
        "User-Agent": "poker-hand-reviewer", **({"Authorization": f"Bearer {key}"} if key else {})})
    with (opener or urllib.request.urlopen)(req, timeout=timeout_s) as res:
        data = json.loads(res.read())
    rows = data.get("data", data) if isinstance(data, dict) else data
    return [m["id"] if isinstance(m, dict) else str(m) for m in rows]


_NOT_CHAT = ("embed", "tts", "whisper", "image", "audio", "rerank", "moderation", "guard", "vision-only")


def auto(provider: str, n: int, prefer: tuple[str, ...] = (), **kw) -> list[str]:
    """Up to `n` chat-model specs from a provider's listing, names matching `prefer` first."""
    ids = [m for m in list_models(provider, **kw) if not any(x in m.lower() for x in _NOT_CHAT)]
    ids.sort(key=lambda m: (not any(p in m.lower() for p in prefer), m))
    return [f"{provider}:{m}" for m in ids[:n]]
