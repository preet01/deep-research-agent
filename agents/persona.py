"""
Agent A resolves Agent B's system prompt — cached per topic domain, not
rewritten every run (decided in engineering-plan.md §4/§10).
"""

import re

from llm_clients import call_llm
import memory

DOMAIN_SYSTEM = """Classify the topic below into a short domain slug — lowercase,
hyphen-separated, 1-3 words, general enough to cover many future topics in the
same field (e.g. "product-management", "personal-finance", "software-engineering").
Respond with only the slug, nothing else."""

PERSONA_META_PROMPT = """Write a system prompt for a domain-expert critic. Name a
specific expertise and a specific context that would actually be closer to this
topic than a generalist (e.g. "senior PM hiring manager who has sat on hiring
panels," not "product management expert"). State that the critic reviews plans,
not finished work, and that critique must be actionable — every point has to name
something a search could go verify, not just a restated preference. Do not pad to
a target length. Do not invent expertise the topic doesn't call for — a narrower,
more specific persona beats a longer, vaguer one. This persona will be reused
across many future topics in this same domain, so write it at the domain level,
not tied to today's specific plan.

Output only the system prompt text itself, nothing else."""


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def resolve_persona(config, topic: str) -> tuple[str, str, bool]:
    """Returns (domain_slug, persona_text, was_cached)."""
    domain_raw = call_llm(config, DOMAIN_SYSTEM, f"Topic: {topic}", max_tokens=64)
    domain = _slugify(domain_raw) or "general"

    cached = memory.load_persona(domain)
    if cached:
        return domain, cached, True

    persona_text = call_llm(config, PERSONA_META_PROMPT, f"Topic: {topic}", max_tokens=1024)
    memory.save_persona(domain, persona_text)
    return domain, persona_text, False
