"""Model selection: one `provider:model` string picks the adapter, the endpoint and the key.

    anthropic:claude-sonnet-5-5
    openrouter:meta-llama/llama-3.3-70b-instruct:free
    groq:llama-3.3-70b-versatile
    llm7:gpt-4.1-nano-2025-04-14          (LLM7_API_KEY, free)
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


PROVIDERS: dict[str, Provider] = {
    "openai": Provider("https://api.openai.com/v1", "OPENAI_API_KEY", "paid"),
    "openrouter": Provider("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
                           "one key for many models; ids ending in :free cost nothing but are capped per day"),
    "groq": Provider("https://api.groq.com/openai/v1", "GROQ_API_KEY", "free tier with a key"),
    "gemini": Provider("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY",
                       "free tier with a key"),
    "cerebras": Provider("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY", "free tier with a key"),
    "mistral": Provider("https://api.mistral.ai/v1", "MISTRAL_API_KEY", "free tier with a key"),
    "nvidia": Provider("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY", "free development tier with a key"),
    "llm7": Provider("https://api.llm7.io/v1", "LLM7_API_KEY", "free key from dash.llm7.io"),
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
        return p.base_url, None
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


def auto(provider: str, n: int, prefer: tuple[str, ...] = (), only: str = "", **kw) -> list[str]:
    """Up to `n` chat-model specs from a provider's listing, names matching `prefer` first. `only`
    keeps just the ids containing that text."""
    ids = [m.removeprefix("models/") for m in list_models(provider, **kw)]
    ids = [m for m in ids if not any(x in m.lower() for x in _NOT_CHAT) and only.lower() in m.lower()]
    ids.sort(key=lambda m: (not any(p in m.lower() for p in prefer), m))
    return [f"{provider}:{m}" for m in ids[:n]]
