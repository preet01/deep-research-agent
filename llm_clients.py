"""Compatibility facade over modular model and discovery providers.

Existing agents keep calling these functions while provider-specific code lives
under ``providers/``. New agents should depend on this facade or on an injected
application service, never directly on a vendor SDK.
"""

from providers import discovery, models
import logging_utils


def call_llm(config, system: str, user_message: str, extended_thinking: bool = False,
             max_tokens: int = 4096) -> str:
    result = models.generate(
        config, system, user_message, extended_thinking=extended_thinking,
        max_tokens=max_tokens,
    )
    logging_utils.log_call(
        system, user_message, result.text, provider=result.provider,
        extra={"model": result.model},
    )
    return result.text


def call_editor_review(config, system: str, user_message: str, max_tokens: int = 8000) -> str:
    result = models.generate(
        config, system, user_message, extended_thinking=True, max_tokens=max_tokens,
        provider=config.editor_provider,
    )
    logging_utils.log_call(
        system, user_message, result.text, provider=f"editor:{result.provider}",
        extra={"model": result.model},
    )
    return result.text


def call_opus_review(config, system: str, user_message: str, max_tokens: int = 8000) -> str:
    """Backward-compatible name; the configured editor provider now owns this call."""
    return call_editor_review(config, system, user_message, max_tokens)


def call_gemini_search(config, instruction: str, max_queries: int = 3):
    """Backward-compatible name; dispatches to the configured discovery provider."""
    return discovery.discover(config, instruction, max_queries)


def call_gemini_deep_read(config, instruction: str):
    """Compatibility path for explicit lookups using the selected discovery adapter."""
    return discovery.discover(config, instruction, max_queries=3)
