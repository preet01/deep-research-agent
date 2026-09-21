"""Validated run configuration with independent model and discovery choices."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
DEFAULT_PERSONAL_CONFIG = Path.home() / ".config" / "deep-research-agent" / "settings.env"
PERSONAL_CONFIG_FILE = Path(
    os.environ.get("DRA_CONFIG_FILE", str(DEFAULT_PERSONAL_CONFIG))
).expanduser()
LEGACY_REPO_CONFIG = ROOT / ".env"


def _load_personal_settings() -> Path:
    """Load secrets from outside the source tree.

    A repository-local ``.env`` remains a read-only migration fallback for
    existing installations. New installations should use PERSONAL_CONFIG_FILE.
    Environment variables already supplied by the process take precedence.
    """
    selected = PERSONAL_CONFIG_FILE if PERSONAL_CONFIG_FILE.exists() else LEGACY_REPO_CONFIG
    if selected.exists():
        load_dotenv(dotenv_path=selected, override=False)
    return selected


ACTIVE_CONFIG_FILE = _load_personal_settings()

REASONING_PROVIDERS = {"claude", "gemini", "ollama"}
SEARCH_PROVIDERS = {"gemini", "brave", "searxng", "none"}
OVERRIDE_KEYS = {
    "reasoningProvider", "editorProvider", "searchProvider", "ollamaModel",
    "ollamaBaseUrl", "searxngBaseUrl", "localDocsEnabled",
}


@dataclass(frozen=True)
class RunConfig:
    profile: str
    max_spec_rounds: int
    max_search_rounds: int
    max_branches: int
    max_queries_per_branch: int
    citation_sample_size: int
    confidence_floor: float
    max_currency_checks: int
    reasoning_provider: str
    editor_provider: str
    search_provider: str
    claude_model: str
    gemini_model: str
    gemini_reasoning_model: str
    ollama_model: str
    ollama_base_url: str
    ollama_context_window: int
    ollama_keep_alive: str
    model_timeout_seconds: int
    anthropic_api_key: str
    gemini_api_key: str
    brave_api_key: str
    searxng_base_url: str
    search_result_limit: int
    search_timeout_seconds: int
    local_docs_enabled: bool
    knowledge_dir: str
    local_result_limit: int

    def public_provider_config(self) -> dict:
        return {
            "reasoningProvider": self.reasoning_provider,
            "editorProvider": self.editor_provider,
            "searchProvider": self.search_provider,
            "ollamaModel": self.ollama_model,
            "ollamaBaseUrl": self.ollama_base_url,
            "searxngBaseUrl": self.searxng_base_url,
            "localDocsEnabled": self.local_docs_enabled,
        }


def _choice(overrides: dict, key: str, env_key: str, default: str) -> str:
    return str(overrides.get(key, os.environ.get(env_key, default))).strip()


def _safe_endpoint(value: str, field: str) -> str:
    if not value.startswith(("http://127.0.0.1", "http://localhost", "https://")):
        raise ValueError(f"{field} must use localhost, 127.0.0.1, or HTTPS")
    return value.rstrip("/")


def validate_provider_overrides(value) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("providers must be an object")
    unknown = set(value) - OVERRIDE_KEYS
    if unknown:
        raise ValueError(f"Unknown provider settings: {', '.join(sorted(unknown))}")
    clean = dict(value)
    for key in ("reasoningProvider", "editorProvider", "searchProvider", "ollamaModel",
                "ollamaBaseUrl", "searxngBaseUrl"):
        if key in clean and not isinstance(clean[key], str):
            raise ValueError(f"{key} must be text")
    if "localDocsEnabled" in clean and not isinstance(clean["localDocsEnabled"], bool):
        raise ValueError("localDocsEnabled must be true or false")
    return clean


def load_config(profile: str = "test", overrides: dict | None = None) -> RunConfig:
    overrides = validate_provider_overrides(overrides)
    if profile not in ("test", "full"):
        raise ValueError(f"Unknown profile: {profile!r}. Use 'test' or 'full'.")

    reasoning = _choice(overrides, "reasoningProvider", "REASONING_PROVIDER", "claude").lower()
    editor = _choice(overrides, "editorProvider", "EDITOR_PROVIDER", reasoning).lower()
    search = _choice(overrides, "searchProvider", "SEARCH_PROVIDER", "gemini").lower()
    if reasoning not in REASONING_PROVIDERS or editor not in REASONING_PROVIDERS:
        raise ValueError("Reasoning and editor providers must be claude, gemini, or ollama")
    if search not in SEARCH_PROVIDERS:
        raise ValueError("Search provider must be gemini, brave, searxng, or none")

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "")
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    brave_key = os.environ.get("BRAVE_SEARCH_API_KEY", "")
    if "claude" in (reasoning, editor) and not anthropic_key:
        raise RuntimeError("ANTHROPIC_API_KEY is required by the selected model provider.")
    if ("gemini" in (reasoning, editor) or search == "gemini") and not gemini_key:
        raise RuntimeError("GEMINI_API_KEY is required by the selected Gemini provider.")
    if search == "brave" and not brave_key:
        raise RuntimeError("BRAVE_SEARCH_API_KEY is required when web discovery uses Brave.")

    ollama_url = _safe_endpoint(
        _choice(overrides, "ollamaBaseUrl", "OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        "Ollama URL",
    )
    searxng_url = _choice(overrides, "searxngBaseUrl", "SEARXNG_BASE_URL", "http://127.0.0.1:8080")
    if search == "searxng":
        searxng_url = _safe_endpoint(searxng_url, "SearXNG URL")

    limits = dict(max_spec_rounds=2, max_search_rounds=2, max_branches=3,
                  max_queries_per_branch=1, citation_sample_size=2,
                  max_currency_checks=12) if profile == "test" else dict(
        max_spec_rounds=4, max_search_rounds=6, max_branches=6,
        max_queries_per_branch=3, citation_sample_size=6, max_currency_checks=30,
    )
    return RunConfig(
        profile=profile, confidence_floor=0.75, **limits,
        reasoning_provider=reasoning, editor_provider=editor, search_provider=search,
        claude_model=os.environ.get("CLAUDE_MODEL", "claude-sonnet-5"),
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite"),
        gemini_reasoning_model=os.environ.get("GEMINI_REASONING_MODEL", "gemini-3.6-flash"),
        ollama_model=_choice(overrides, "ollamaModel", "OLLAMA_MODEL", "qwen3:14b"),
        ollama_base_url=ollama_url,
        ollama_context_window=int(os.environ.get("OLLAMA_CONTEXT_WINDOW", "16384")),
        ollama_keep_alive=os.environ.get("OLLAMA_KEEP_ALIVE", "15m"),
        model_timeout_seconds=int(os.environ.get("MODEL_TIMEOUT_SECONDS", "300")),
        anthropic_api_key=anthropic_key, gemini_api_key=gemini_key, brave_api_key=brave_key,
        searxng_base_url=searxng_url,
        search_result_limit=int(os.environ.get("SEARCH_RESULT_LIMIT", "5")),
        search_timeout_seconds=int(os.environ.get("SEARCH_TIMEOUT_SECONDS", "30")),
        local_docs_enabled=bool(overrides.get(
            "localDocsEnabled", os.environ.get("LOCAL_DOCS_ENABLED", "false").lower() == "true"
        )),
        knowledge_dir=os.environ.get("KNOWLEDGE_DIR", str(ROOT / "knowledge")),
        local_result_limit=int(os.environ.get("LOCAL_RESULT_LIMIT", "5")),
    )


def provider_catalog() -> dict:
    """Safe UI metadata. Credentials themselves never leave the server."""
    reasoning = os.environ.get("REASONING_PROVIDER", "claude")
    return {
        "defaults": {
            "reasoningProvider": reasoning,
            "editorProvider": os.environ.get("EDITOR_PROVIDER", reasoning),
            "searchProvider": os.environ.get("SEARCH_PROVIDER", "gemini"),
            "ollamaModel": os.environ.get("OLLAMA_MODEL", "qwen3:14b"),
            "ollamaBaseUrl": os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            "searxngBaseUrl": os.environ.get("SEARXNG_BASE_URL", "http://127.0.0.1:8080"),
            "localDocsEnabled": os.environ.get("LOCAL_DOCS_ENABLED", "false").lower() == "true",
        },
        "readiness": {
            "claude": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "gemini": bool(os.environ.get("GEMINI_API_KEY")),
            "brave": bool(os.environ.get("BRAVE_SEARCH_API_KEY")),
            "ollama": "checked when research starts",
            "searxng": "checked when research starts",
        },
        "knowledgeDirectory": os.environ.get("KNOWLEDGE_DIR", str(ROOT / "knowledge")),
    }
