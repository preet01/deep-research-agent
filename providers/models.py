"""Model-provider adapters behind one small, testable interface."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelResult:
    text: str
    provider: str
    model: str


def generate(config, system: str, user_message: str, *, extended_thinking: bool,
             max_tokens: int, provider: str | None = None) -> ModelResult:
    selected = provider or config.reasoning_provider
    if selected == "ollama":
        return _ollama(config, system, user_message, max_tokens)
    if selected == "gemini":
        return _gemini(config, system, user_message, extended_thinking, max_tokens)
    if selected == "claude":
        return _claude(config, system, user_message, extended_thinking, max_tokens)
    raise ValueError(f"Unknown model provider: {selected!r}")


def _ollama(config, system: str, user_message: str, max_tokens: int) -> ModelResult:
    payload = json.dumps({
        "model": config.ollama_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ],
        "stream": False,
        "keep_alive": config.ollama_keep_alive,
        "options": {
            "num_ctx": config.ollama_context_window,
            "num_predict": max_tokens,
            "temperature": 0.1,
        },
    }).encode("utf-8")
    request = urllib.request.Request(
        config.ollama_base_url.rstrip("/") + "/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=config.model_timeout_seconds) as response:
            body = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama returned HTTP {exc.code}: {detail[:500]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {config.ollama_base_url}. Start Ollama and pull "
            f"the configured model ({config.ollama_model}). Details: {exc.reason}"
        ) from exc
    text = ((body.get("message") or {}).get("content") or "").strip()
    if not text:
        raise RuntimeError(f"Ollama model {config.ollama_model!r} returned an empty response.")
    return ModelResult(text=text, provider="ollama", model=config.ollama_model)


def _claude(config, system: str, user_message: str, extended_thinking: bool,
            max_tokens: int) -> ModelResult:
    from anthropic import Anthropic

    model = config.claude_model
    kwargs = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user_message}],
    }
    if extended_thinking:
        kwargs["thinking"] = {"type": "enabled", "budget_tokens": 2048}
        kwargs["max_tokens"] = max_tokens + 2048
    response = Anthropic(api_key=config.anthropic_api_key).messages.create(**kwargs)
    text = "\n".join(block.text for block in response.content if block.type == "text").strip()
    return ModelResult(text=text, provider="claude", model=model)


def _is_transient_gemini_error(exc: Exception) -> bool:
    message = str(exc).lower()
    if "prepayment credits are depleted" in message or "billing" in message:
        return False
    return any(marker in message for marker in (
        "429", "500", "502", "503", "504", "unavailable", "deadline expired",
        "resource exhausted", "internal server error", "timed out", "timeout",
    ))


def gemini_with_retry(operation):
    for attempt in range(3):
        try:
            return operation()
        except Exception as exc:
            if attempt == 2 or not _is_transient_gemini_error(exc):
                raise
            time.sleep(1 + attempt * 2)


def _gemini(config, system: str, user_message: str, extended_thinking: bool,
            max_tokens: int) -> ModelResult:
    from google import genai
    from google.genai import types

    # Keep the client alive for the complete request and retry cycle. Creating
    # it inside the retry lambda can close its underlying HTTP client before a
    # lazy SDK request finishes.
    client = genai.Client(api_key=config.gemini_api_key)
    thinking_budget = 4096 if extended_thinking else 2048
    output_budget = max_tokens + thinking_budget + 6000
    response = None
    for attempt in range(2):
        response = gemini_with_retry(lambda: client.models.generate_content(
            model=config.gemini_reasoning_model,
            contents=user_message,
            config=types.GenerateContentConfig(
                max_output_tokens=output_budget,
                system_instruction=system,
                thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget),
            ),
        ))
        reason = str(response.candidates[0].finish_reason) if response.candidates else ""
        if "MAX_TOKENS" not in reason or attempt == 1:
            break
        output_budget *= 2
    text = (response.text or "").strip() if response else ""
    if not text:
        raise RuntimeError(f"Gemini model {config.gemini_reasoning_model!r} returned an empty response.")
    return ModelResult(text=text, provider="gemini", model=config.gemini_reasoning_model)
