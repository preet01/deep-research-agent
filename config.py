"""
Run configuration. TEST profile is deliberately cheap and fast — a handful of
API calls total — so the first few real runs are quick to validate before
scaling up to the FULL profile. See engineering-plan.md for what each cap
maps to (spec loop, search loop, tree ceiling, citation sample size).
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Explicit path, not a bare load_dotenv() — that searches the current working
# directory and walks upward, which silently does nothing if you run
# `python main.py` from somewhere other than this folder. This always finds
# the .env that lives next to config.py, regardless of cwd.
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))


@dataclass(frozen=True)
class RunConfig:
    profile: str

    max_spec_rounds: int
    max_search_rounds: int
    max_branches: int
    max_queries_per_branch: int
    citation_sample_size: int
    confidence_floor: float

    # "claude" or "gemini" — which provider handles every reasoning-heavy agent
    # (spec A/B, tree insertion, critique, citations, report assembly). The
    # Search Agent stays on Gemini's google_search grounding tool regardless —
    # that part isn't provider-swappable, since grounding is what gives us
    # groundingSupports/confidence scores the design relies on (see
    # engineering-plan.md §6). Swap by setting REASONING_PROVIDER in .env, no
    # code change needed — every agent calls llm_clients.call_llm(), which
    # dispatches on this field.
    reasoning_provider: str

    claude_model: str
    gemini_model: str
    # search only — the grounding tool call, always Gemini regardless of reasoning_provider
    gemini_reasoning_model: str
    # used for reasoning calls when reasoning_provider == "gemini" — deliberately a stronger,
    # non-"lite" model than gemini_model. Reasoning is the low-volume, judgment-heavy path
    # (spec A/B, tree insertion, critique, citations, report assembly) — worth paying for
    # quality there even while search stays on the cheap/fast lite model that fires far more often.

    anthropic_api_key: str
    gemini_api_key: str


def load_config(profile: str = "test") -> RunConfig:
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "")
    gemini_key = os.environ.get("GEMINI_API_KEY", "")

    reasoning_provider = os.environ.get("REASONING_PROVIDER", "claude").strip().lower()
    if reasoning_provider not in ("claude", "gemini"):
        raise ValueError(
            f"REASONING_PROVIDER must be 'claude' or 'gemini', got {reasoning_provider!r}"
        )

    if reasoning_provider == "claude" and not anthropic_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set (required — REASONING_PROVIDER=claude). "
            "Copy .env.example to .env in this folder and fill it in."
        )
    if not gemini_key:
        # Always required — the Search Agent uses Gemini grounding regardless of
        # REASONING_PROVIDER.
        raise RuntimeError(
            "GEMINI_API_KEY is not set (required for the Search Agent regardless "
            "of REASONING_PROVIDER). Copy .env.example to .env and fill it in."
        )

    claude_model = os.environ.get("CLAUDE_MODEL", "claude-sonnet-5")
    # gemini-2.5-flash (the old default here) is a 404 as of this pass — no longer
    # available to new users. gemini-3.1-flash-lite is confirmed live for this key,
    # including with the google_search grounding tool (groundingSupports present).
    gemini_model = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
    # Live-tested this pass: gemini-3.6-flash returns real content under the same
    # system_instruction + thinking_config pattern call_llm uses. gemini-3.5-flash
    # and gemini-3.1-pro-preview both came back empty under the same test (likely
    # a thinking-token-budget quirk, not investigated further) — not worth the risk
    # as a default.
    gemini_reasoning_model = os.environ.get("GEMINI_REASONING_MODEL", "gemini-3.6-flash")

    if profile == "test":
        # ~1 branch worth of real work end to end, a few dollars at most.
        # Enough to prove every node in the graph actually fires correctly.
        return RunConfig(
            profile="test",
            max_spec_rounds=2,
            max_search_rounds=2,
            max_branches=3,
            max_queries_per_branch=1,
            citation_sample_size=2,
            confidence_floor=0.75,
            reasoning_provider=reasoning_provider,
            claude_model=claude_model,
            gemini_model=gemini_model,
            gemini_reasoning_model=gemini_reasoning_model,
            anthropic_api_key=anthropic_key,
            gemini_api_key=gemini_key,
        )
    elif profile == "full":
        # Matches the caps decided in engineering-plan.md.
        return RunConfig(
            profile="full",
            max_spec_rounds=4,
            max_search_rounds=6,
            max_branches=6,
            max_queries_per_branch=3,
            citation_sample_size=6,
            confidence_floor=0.75,
            reasoning_provider=reasoning_provider,
            claude_model=claude_model,
            gemini_model=gemini_model,
            gemini_reasoning_model=gemini_reasoning_model,
            anthropic_api_key=anthropic_key,
            gemini_api_key=gemini_key,
        )
    else:
        raise ValueError(f"Unknown profile: {profile!r}. Use 'test' or 'full'.")
