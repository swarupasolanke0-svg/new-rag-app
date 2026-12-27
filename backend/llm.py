"""Streaming chat completion against OpenRouter (OpenAI-compatible).

Model selection:
  1. Use OPENROUTER_MODEL if it is free (pricing is 0, or its id ends in ':free').
  2. If it is NOT free, use the FALLBACK model 'openrouter/free' instead.
  3. If the chosen model errors before producing any text (not found, rate limited,
     no free endpoint, ...), retry once with the fallback.
"""
import json
import os
from typing import Iterator

import requests

BASE = "https://openrouter.ai/api/v1"
URL = f"{BASE}/chat/completions"
FALLBACK = "openrouter/free"
DEFAULT_MODEL = FALLBACK  # openrouter/free: auto-picks an available free model

_free_cache: dict[str, bool] = {}


def configured_model() -> str:
    return os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def _is_free(model: str) -> bool:
    if model == FALLBACK or model.endswith(":free"):
        return True
    if model in _free_cache:
        return _free_cache[model]
    free = False  # unknown / unverifiable -> treat as not free (safe)
    try:
        r = requests.get(f"{BASE}/models", timeout=15)
        for m in r.json().get("data", []):
            if m.get("id") == model:
                p = m.get("pricing") or {}
                free = all(float(p.get(k, 0) or 0) == 0 for k in ("prompt", "completion"))
                break
    except Exception:
        pass
    _free_cache[model] = free
    return free


def model_name() -> str:
    """The model that will actually be used."""
    m = configured_model()
    return m if _is_free(m) else FALLBACK


def _stream(model: str, messages: list[dict], key: str) -> Iterator[str]:
    r = requests.post(
        URL,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": model, "messages": messages, "stream": True, "temperature": 0.2},
        stream=True,
        timeout=120,
    )
    if r.status_code != 200:
        raise RuntimeError(f"OpenRouter {r.status_code}: {r.text[:300]}")
    r.encoding = "utf-8"
    for line in r.iter_lines(decode_unicode=True):
        if not line or line.startswith(":") or not line.startswith("data: "):
            continue  # blank lines / OpenRouter keep-alive comments
        payload = line[6:].strip()
        if payload == "[DONE]":
            break
        chunk = json.loads(payload)
        if chunk.get("error"):
            raise RuntimeError(str(chunk["error"].get("message", chunk["error"])))
        for choice in chunk.get("choices", []):
            # Reasoning models also send delta.reasoning; we only forward the answer.
            text = (choice.get("delta") or {}).get("content")
            if text:
                yield text


def stream_chat(messages: list[dict]) -> Iterator[str]:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (see backend/.env.example)")

    model = model_name()
    produced = False
    try:
        for tok in _stream(model, messages, key):
            produced = True
            yield tok
    except (RuntimeError, requests.RequestException):
        # Only fall back if nothing was streamed yet and we aren't already on the fallback.
        if produced or model == FALLBACK:
            raise
        yield from _stream(FALLBACK, messages, key)
