"""Late-stage availability checks for action-oriented recommendations.

Grounding establishes that a source supported a claim when Gemini saw it. It
does not establish that a named restaurant, product, API, course, or other
thing a reader may act on is still available. This module performs that
separate, current-status check before report writing.
"""

import json
from datetime import date

from llm_clients import call_gemini_search, call_llm


EXTRACT_SYSTEM = """Extract only the specific, named things a reader is being
asked to act on from the research evidence: places to visit, products to buy,
courses to enroll in, APIs/libraries to use, services to sign up for, etc.
Do not include broad categories, regulators, search platforms, or incidental
examples. List product generations separately and prioritize actual options
over sources of information. Return ONLY JSON:
{"candidates":[{"name":"exact name","kind":"restaurant|product|course|software|service|other","location_or_context":"short disambiguator"}]}"""


def _parse_json_object(text: str) -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return {}
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def extract_candidates(config, tree, limit: int) -> list[dict]:
    """Use the actual source-backed tree, not report prose, to find candidates."""
    evidence = []
    for path, finding in tree.all_leaves_with_path():
        text = (finding.segment_text or finding.text or "").replace("\n", " ")
        evidence.append(f"[{' > '.join(path)}] {text[:700]}")
    reply = call_llm(
        config,
        EXTRACT_SYSTEM,
        "Evidence:\n" + "\n".join(evidence)[:30_000],
        max_tokens=1600,
    )
    payload = _parse_json_object(reply)
    candidates = []
    seen = set()
    for item in payload.get("candidates", []):
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        kind = item.get("kind", "other")
        context = item.get("location_or_context", "")
        if not isinstance(name, str) or not name.strip():
            continue
        key = name.strip().casefold()
        if key in seen:
            continue
        seen.add(key)
        candidates.append({
            "name": name.strip(),
            "kind": kind if isinstance(kind, str) else "other",
            "location_or_context": context.strip() if isinstance(context, str) else "",
        })
    return candidates[:limit]


def check_candidate(config, candidate: dict) -> dict:
    """Fail closed: unclear or malformed answers become uncertain, never active."""
    name = candidate["name"]
    kind = candidate["kind"]
    context = candidate.get("location_or_context") or "the report's stated context"
    instruction = f"""Verify whether this exact recommendation is currently
actionable as of {date.today().isoformat()}.

Candidate: {name}
Type: {kind}
Location/context: {context}

Search specifically for current availability and negative signals: permanently
closed, discontinued, sunset, deprecated, acquired, relocated, unavailable, or
replaced. Prefer the official site, official registry, current business profile,
or authoritative documentation. For a physical venue, distinguish a daily
"closed now" status from permanent closure. Do not infer active status merely
because an old review, menu, or directory page exists.

For a versioned product, also determine its generation status. Mark it "current"
only if it is the manufacturer's newest currently sold generation in this product
line; mark it "legacy" if a newer generation has replaced it, even if retailers
still sell remaining stock. Name that newer generation when known. Do not merge
two generations into one recommendation.

Return ONLY JSON:
{{"status":"active"|"inactive"|"uncertain","generation_status":"current"|"legacy"|"not_applicable"|"unknown","successor":"exact newer product name or empty string","summary":"one concise evidence-based sentence","checked_date":"{date.today().isoformat()}"}}"""
    answer, findings = call_gemini_search(config, instruction, max_queries=2)
    payload = _parse_json_object(answer)
    status = payload.get("status")
    if status not in ("active", "inactive", "uncertain"):
        status = "uncertain"
    summary = payload.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        summary = "Current availability could not be determined from the checked sources."
    if not any(item.get("source_url") for item in findings):
        status = "uncertain"
        summary = "No supporting source was returned; current availability is not verified."
        payload["generation_status"] = "unknown"
        payload["successor"] = ""
    return {
        **candidate,
        "status": status,
        "generation_status": payload.get("generation_status") if payload.get("generation_status") in (
            "current", "legacy", "not_applicable", "unknown"
        ) else "unknown",
        "successor": payload.get("successor", "").strip()
        if isinstance(payload.get("successor"), str) else "",
        "summary": summary.strip(),
        "checked_date": date.today().isoformat(),
        "sources": [
            {"title": item.get("source_title", ""), "url": item.get("source_url", "")}
            for item in findings[:5]
        ],
    }


def run_currency_checks(config, tree) -> list[dict]:
    checks = [
        check_candidate(config, candidate)
        for candidate in extract_candidates(config, tree, config.max_currency_checks)
    ]
    # Successors discovered late must be checked as distinct options too.
    known = {item["name"].casefold() for item in checks}
    for item in list(checks):
        successor = item.get("successor", "")
        if successor and successor.casefold() not in known:
            known.add(successor.casefold())
            checks.append(check_candidate(config, {"name": successor, "kind": item["kind"],
                "location_or_context": item.get("location_or_context", "")}))
    return checks
