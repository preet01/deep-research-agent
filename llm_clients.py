"""Thin wrappers so agent modules don't each hand-roll SDK calls."""

from anthropic import Anthropic
from google import genai
from google.genai import types as genai_types

import logging_utils


def claude_client(config) -> Anthropic:
    return Anthropic(api_key=config.anthropic_api_key)


def gemini_client(config) -> genai.Client:
    return genai.Client(api_key=config.gemini_api_key)


def call_llm(config, system: str, user_message: str, extended_thinking: bool = False, max_tokens: int = 4096) -> str:
    """
    Every reasoning-heavy agent (spec A/B, tree insertion, critique, citations,
    report assembly) calls this instead of a provider SDK directly. Dispatches
    on config.reasoning_provider — flip REASONING_PROVIDER in .env and every
    agent moves to Gemini (or back to Claude) with no code change. The Search
    Agent (search.py) is unaffected either way — it always uses Gemini
    grounding specifically, since the design depends on groundingSupports
    confidence scores that only that tool provides (engineering-plan.md §6).
    """
    if config.reasoning_provider == "gemini":
        result = _call_gemini_reasoning(config, system, user_message, extended_thinking, max_tokens)
    else:
        result = _call_claude_reasoning(config, system, user_message, extended_thinking, max_tokens)
    logging_utils.log_call(system, user_message, result, provider=config.reasoning_provider)
    return result


def _call_claude_reasoning(config, system: str, user_message: str, extended_thinking: bool, max_tokens: int) -> str:
    client = claude_client(config)
    kwargs = {
        "model": config.claude_model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user_message}],
    }
    if extended_thinking:
        # Budget kept modest — these are judgment calls (placement, critique), not
        # open-ended exploration. Raise budget_tokens if responses feel shallow.
        kwargs["thinking"] = {"type": "enabled", "budget_tokens": 2048}
        kwargs["max_tokens"] = max_tokens + 2048

    response = client.messages.create(**kwargs)
    text_blocks = [b.text for b in response.content if b.type == "text"]
    return "\n".join(text_blocks).strip()


def _call_gemini_reasoning(config, system: str, user_message: str, extended_thinking: bool, max_tokens: int) -> str:
    """
    Plain (non-grounded) Gemini call — no google_search tool here, this is the
    Gemini equivalent of a Claude reasoning call. Uses gemini_reasoning_model,
    NOT gemini_model (search stays on the "lite" model regardless).

    gemini-3.6-flash's "thinking" is mandatory — thinking_budget=0 is rejected
    outright by the API — and the budget you request is a soft hint the model
    routinely blows past (observed 1.9k-7.5k thinking tokens on a plain
    300-word writing task while asking for 512-4096). Left unhandled, this
    silently truncates every response mid-sentence: a live test on
    report_assembly's exact call shape returned 1438 thinking tokens against a
    1500-token budget, leaving ~60 tokens for the actual answer. Two
    mitigations: a generous fixed cushion on top of what the caller actually
    wants visible, and a one-time retry at double the budget if a response
    still comes back cut off (finish_reason MAX_TOKENS) rather than silently
    returning a truncated answer.
    """
    client = gemini_client(config)
    thinking_budget = 4096 if extended_thinking else 2048
    output_budget = max_tokens + thinking_budget + 6000  # cushion, see docstring

    response = None
    for attempt in range(2):
        response = client.models.generate_content(
            model=config.gemini_reasoning_model,
            contents=user_message,
            config=genai_types.GenerateContentConfig(
                max_output_tokens=output_budget,
                system_instruction=system,
                thinking_config=genai_types.ThinkingConfig(thinking_budget=thinking_budget),
            ),
        )
        finish_reason = str(response.candidates[0].finish_reason) if response.candidates else ""
        if "MAX_TOKENS" not in finish_reason:
            break
        if attempt == 0:
            output_budget *= 2  # retry once, doubled — see docstring

    text = (response.text or "").strip() if response else ""
    if response and response.candidates and "MAX_TOKENS" in str(response.candidates[0].finish_reason):
        print(f"  [warning] Gemini reasoning call still truncated after retry (budget={output_budget}) — "
              f"response may be incomplete: {text[:100]!r}")
    return text


def call_claude_web_fetch(config, system: str, user_message: str, max_tokens: int = 2048) -> str:
    """
    Used only by the Citations Agent to pull a full source page for its sample
    (engineering-plan.md §6). NOT wired into the graph yet — the tool type string
    and beta header below were not re-verified against current docs in this pass
    (only the web_search tool page was fetched, not web_fetch's). Check
    platform.claude.com/docs/en/agents-and-tools/tool-use/web-fetch-tool for the
    current tool type before enabling citations.py's optional deep-fetch path.
    """
    client = claude_client(config)
    response = client.messages.create(
        model=config.claude_model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user_message}],
        tools=[{"type": "web_fetch_20250910", "name": "web_fetch", "max_uses": 3}],
        extra_headers={"anthropic-beta": "web-fetch-2025-09-10"},
    )
    text_blocks = [b.text for b in response.content if b.type == "text"]
    return "\n".join(text_blocks).strip()


def _extract_findings(response, answer_text: str) -> list[dict]:
    """Shared groundingSupports/groundingChunks -> findings parsing, used by
    both call_gemini_search and call_gemini_deep_read."""
    findings = []
    candidate = response.candidates[0] if response.candidates else None
    metadata = getattr(candidate, "grounding_metadata", None) if candidate else None
    if metadata and getattr(metadata, "grounding_supports", None):
        chunks = metadata.grounding_chunks or []
        for support in metadata.grounding_supports:
            seg = support.segment
            indices = support.grounding_chunk_indices or []
            scores = support.confidence_scores or []
            for i, chunk_idx in enumerate(indices):
                if chunk_idx >= len(chunks):
                    continue
                web = getattr(chunks[chunk_idx], "web", None)
                if not web:
                    continue
                findings.append({
                    "segment_text": seg.text if seg else answer_text[:200],
                    "confidence": scores[i] if i < len(scores) else None,
                    "source_url": web.uri,
                    "source_title": web.title,
                })
    return findings


def call_gemini_search(config, instruction: str, max_queries: int = 3):
    """
    Runs a Gemini call with Google Search grounding enabled.
    Returns (answer_text, findings) where findings is a list of dicts:
        {"segment_text", "confidence", "source_url", "source_title"}
    extracted from groundingSupports / groundingChunks.
    """
    client = gemini_client(config)
    tools = [genai_types.Tool(google_search=genai_types.GoogleSearch())]

    response = client.models.generate_content(
        model=config.gemini_model,
        contents=(
            f"{instruction}\n\n"
            f"Use at most {max_queries} distinct searches. Prefer primary sources and "
            f"official documentation over blog posts and content aggregators."
        ),
        config=genai_types.GenerateContentConfig(tools=tools),
    )

    answer_text = response.text or ""
    findings = _extract_findings(response, answer_text)

    logging_utils.log_call(
        "(gemini google_search grounding, no separate system prompt)", instruction, answer_text,
        provider="gemini-search", extra={"findings_count": len(findings)},
    )
    return answer_text, findings


def call_gemini_deep_read(config, instruction: str):
    """
    For explicit "go find and read X" requests (extraction.py) — enables BOTH
    google_search and url_context in the same call, so Gemini can search to
    locate the specific page (e.g. a job posting), then read that page in
    full rather than working off a search-result snippet. This is the tool
    combination Google's own docs describe as "search broadly, then read
    deeply" — the piece flagged as researched-but-not-built in
    engineering-plan.md §6, now wired in for this specific use case.
    Same return shape as call_gemini_search: (answer_text, findings).
    """
    client = gemini_client(config)
    tools = [
        genai_types.Tool(google_search=genai_types.GoogleSearch()),
        genai_types.Tool(url_context=genai_types.UrlContext()),
    ]

    response = client.models.generate_content(
        model=config.gemini_model,
        contents=(
            f"{instruction}\n\n"
            f"First search to find the specific, current page this refers to, then read that "
            f"page in full (not just a search snippet) before answering. Be concrete and "
            f"specific — list the actual items found (e.g. actual requirements, actual figures), "
            f"not a paraphrase of the page's general topic."
        ),
        config=genai_types.GenerateContentConfig(tools=tools),
    )

    answer_text = response.text or ""
    findings = _extract_findings(response, answer_text)

    logging_utils.log_call(
        "(gemini google_search + url_context, no separate system prompt)", instruction, answer_text,
        provider="gemini-deep-read", extra={"findings_count": len(findings)},
    )
    return answer_text, findings
