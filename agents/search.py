"""
Search Agent — combines local document retrieval with the configured web
discovery adapter. It receives what is already known so later rounds can target
an unresolved question instead of repeating the same broad search.
"""

from llm_clients import call_gemini_search
from providers.local_retrieval import retrieve

INSTRUCTION_TEMPLATE = """Find information for the "{branch}" section of a research
report on: {topic}

What this section needs to cover: {branch_description}
{constraints_block}
Prefer primary sources and official documentation over blog posts and content
aggregators. Prefer evidence that directly answers what is still unresolved.
{known_block}"""


def search_branch(config, topic: str, branch: str, branch_description: str, max_queries: int,
                  constraints: str = "", known_evidence: str = ""):
    """constraints: the scope constraints from Agent A's breakdown (in/out of
    scope, explicit exclusions) — without this, exclusions the user actually
    stated (e.g. "no Maven courses") never reach the search, so violating
    results keep surfacing. Optional so callers that don't have a breakdown
    handy (e.g. targeted follow-up) still work, just without that guardrail."""
    constraints_block = f"\nScope constraints — do not surface results that violate these:\n{constraints}\n" if constraints else "\n"
    known_block = (
        "\nEvidence already collected — avoid repeating it. Search for missing, newer, "
        f"or contradictory evidence:\n{known_evidence[:6000]}\n"
        if known_evidence else ""
    )
    instruction = INSTRUCTION_TEMPLATE.format(
        branch=branch, topic=topic, branch_description=branch_description,
        constraints_block=constraints_block, known_block=known_block,
    )
    local_findings = retrieve(config, instruction)
    answer_text, web_findings = call_gemini_search(config, instruction, max_queries=max_queries)
    findings = _deduplicate(local_findings + web_findings)
    return answer_text, findings


def _deduplicate(findings: list[dict]) -> list[dict]:
    seen = set()
    result = []
    for finding in findings:
        key = (finding.get("source_url", ""), finding.get("segment_text", "")[:240].casefold())
        if key in seen:
            continue
        seen.add(key)
        result.append(finding)
    return result
