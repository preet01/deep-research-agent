"""Interchangeable web-discovery adapters.

Gemini returns model-generated grounded spans. Brave and SearXNG return search
snippets. These are deliberately labelled so the rest of the app never treats
a snippet or synthesis as a quotation from a fetched webpage.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request

import logging_utils
from providers.models import gemini_with_retry


def discover(config, instruction: str, max_queries: int = 3):
    if config.search_provider == "gemini":
        return _gemini(config, instruction, max_queries)
    if config.search_provider == "brave":
        return _brave(config, instruction)
    if config.search_provider == "searxng":
        return _searxng(config, instruction)
    if config.search_provider == "none":
        return "Web discovery disabled for this run.", []
    raise ValueError(f"Unknown search provider: {config.search_provider!r}")


def _gemini(config, instruction: str, max_queries: int):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.gemini_api_key)
    response = gemini_with_retry(lambda: client.models.generate_content(
        model=config.gemini_model,
        contents=(f"{instruction}\n\nUse at most {max_queries} distinct searches. "
                  "Prefer primary sources and official documentation."),
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())]
        ),
    ))
    answer = response.text or ""
    findings = _extract_gemini_findings(response, answer)
    logging_utils.log_call(
        "Gemini grounded web discovery", instruction, answer, provider="search:gemini",
        extra={"findings_count": len(findings)},
    )
    return answer, findings

def _extract_gemini_findings(response, answer: str) -> list[dict]:
    findings = []
    candidate = response.candidates[0] if response.candidates else None
    metadata = getattr(candidate, "grounding_metadata", None) if candidate else None
    if metadata and getattr(metadata, "grounding_supports", None):
        chunks = metadata.grounding_chunks or []
        for support in metadata.grounding_supports:
            segment = support.segment
            for chunk_index in support.grounding_chunk_indices or []:
                if chunk_index >= len(chunks):
                    continue
                web = getattr(chunks[chunk_index], "web", None)
                if not web:
                    continue
                findings.append(_finding(
                    segment.text if segment else answer[:300], web.uri, web.title,
                    "generated_grounded_span", True,
                ))
    if not findings and answer.strip():
        findings.append(_finding(
            answer.strip(), "", "Ungrounded model response", "generated_synthesis", False,
        ))
    return findings


def _brave(config, instruction: str):
    query = urllib.parse.urlencode({"q": instruction, "count": config.search_result_limit,
                                    "extra_snippets": "true"})
    request = urllib.request.Request(
        "https://api.search.brave.com/res/v1/web/search?" + query,
        headers={"Accept": "application/json", "X-Subscription-Token": config.brave_api_key},
    )
    with urllib.request.urlopen(request, timeout=config.search_timeout_seconds) as response:
        payload = json.loads(response.read())
    rows = (payload.get("web") or {}).get("results") or []
    findings = [_finding(
        " ".join([row.get("description", ""), *(row.get("extra_snippets") or [])]).strip(),
        row.get("url", ""), row.get("title", "Untitled result"), "search_snippet", True,
    ) for row in rows if row.get("description") or row.get("extra_snippets")]
    return _log_raw("brave", instruction, findings)


def _searxng(config, instruction: str):
    query = urllib.parse.urlencode({"q": instruction, "format": "json", "language": "auto"})
    endpoint = config.searxng_base_url.rstrip("/") + "/search?" + query
    with urllib.request.urlopen(endpoint, timeout=config.search_timeout_seconds) as response:
        payload = json.loads(response.read())
    findings = [_finding(
        row.get("content", ""), row.get("url", ""), row.get("title", "Untitled result"),
        "search_snippet", True,
    ) for row in (payload.get("results") or [])[:config.search_result_limit] if row.get("content")]
    return _log_raw("searxng", instruction, findings)


def _finding(text: str, url: str, title: str, evidence_kind: str, grounded: bool):
    return {
        "segment_text": text,
        "confidence": None,
        "source_url": url,
        "source_title": title,
        "evidence_kind": evidence_kind,
        "grounded": grounded,
    }


def _log_raw(provider: str, instruction: str, findings: list[dict]):
    answer = "\n".join(f"- {item['source_title']}: {item['segment_text']}" for item in findings)
    logging_utils.log_call(
        f"Raw {provider} web discovery", instruction, answer, provider=f"search:{provider}",
        extra={"findings_count": len(findings)},
    )
    return answer, findings
