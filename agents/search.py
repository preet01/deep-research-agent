"""
Search Agent — one branch's worth of grounded search per call. Sequential
across branches for this first buildable version (engineering-plan.md's
parallel-fan-out design is a later build-order step — see README "What's not
built yet"). Always Gemini, regardless of REASONING_PROVIDER.
"""

from llm_clients import call_gemini_search

INSTRUCTION_TEMPLATE = """Find information for the "{branch}" section of a research
report on: {topic}

What this section needs to cover: {branch_description}
{constraints_block}
Prefer primary sources and official documentation over blog posts and content
aggregators. Prefer a source you can quote directly over one you can only
paraphrase."""


def search_branch(config, topic: str, branch: str, branch_description: str, max_queries: int, constraints: str = ""):
    """constraints: the scope constraints from Agent A's breakdown (in/out of
    scope, explicit exclusions) — without this, exclusions the user actually
    stated (e.g. "no Maven courses") never reach the search, so violating
    results keep surfacing. Optional so callers that don't have a breakdown
    handy (e.g. targeted follow-up) still work, just without that guardrail."""
    constraints_block = f"\nScope constraints — do not surface results that violate these:\n{constraints}\n" if constraints else "\n"
    instruction = INSTRUCTION_TEMPLATE.format(
        branch=branch, topic=topic, branch_description=branch_description, constraints_block=constraints_block
    )
    answer_text, findings = call_gemini_search(config, instruction, max_queries=max_queries)
    return answer_text, findings
