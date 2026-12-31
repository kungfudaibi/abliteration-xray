#!/usr/bin/env python3
"""Minimal zero-dependency OpenAI-compatible chat completions client."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


def call_chat_completion(
    model: str,
    user_prompt: str,
    system: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 1000,
    json_mode: bool = False,
    timeout: int = 120,
    base_url: str | None = None,
    api_key: str | None = None,
) -> str:
    """Call an OpenAI-compatible ``/chat/completions`` endpoint using stdlib HTTP."""
    resolved_base = (
        base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    ).rstrip("/")
    resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not resolved_key:
        raise RuntimeError("Missing API key: set OPENAI_API_KEY or pass --api-key")

    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user_prompt})

    payload: dict[str, object] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    req = urllib.request.Request(
        f"{resolved_base}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {resolved_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {resolved_base}/chat/completions: {detail}") from exc

    return data["choices"][0]["message"]["content"]
