"""
Spec Agent B — critiques Agent A's plan using the persona Agent A resolved.
Loop control (cap + 2-consecutive-no-change early stop) lives in graph.py;
this module just runs one round.
"""

from llm_clients import call_llm
from typing import Optional

REVISE_SYSTEM = """You are Spec Agent A. Below is Agent B's critique of your plan.
Revise the tree outline to address every point Agent B raised, or explain briefly
why you're not changing something.

Hard constraint: preserve the Topic and research contract. Do not turn a report
about a subject into a report about courses, programs, or resources unless the
Topic explicitly requests those. For a teaching journey, preserve prerequisite
order: foundations first, then changes or mechanisms, then debates and deep
dives. For a decision guide, preserve practical comparison criteria. Do not let
a technical critique override the reader's requested depth or report style.

Output format, exactly:

CHANGED: yes|no
TREE:
- Branch Name: description
..."""


def critique_round(config, persona: str, topic: str, breakdown: str, tree_outline: list[str]) -> str:
    tree_text = "\n".join(f"- {line}" for line in tree_outline)
    user_message = (
        f"Topic: {topic}\n\nStructured breakdown:\n{breakdown}\n\n"
        f"Current plan tree:\n{tree_text}\n\nCritique this plan."
    )
    return call_llm(config, persona, user_message, extended_thinking=True, max_tokens=1024)


def revise_round(config, topic: str, tree_outline: list[str], critique_text: str, research_contract: Optional[dict] = None) -> tuple[bool, list[str]]:
    tree_text = "\n".join(f"- {line}" for line in tree_outline)
    user_message = f"Topic: {topic}\n\nResearch contract: {research_contract or {}}\n\nCurrent tree:\n{tree_text}\n\nAgent B's critique:\n{critique_text}"
    reply = call_llm(config, REVISE_SYSTEM, user_message, max_tokens=1024)

    changed = False
    new_tree = tree_outline
    if "CHANGED:" in reply and "TREE:" in reply:
        changed_part, tree_part = reply.split("TREE:", 1)
        changed = "yes" in changed_part.split("CHANGED:", 1)[1].strip().lower()
        new_tree = [l.strip("- ").strip() for l in tree_part.strip().splitlines() if l.strip()]

    return changed, new_tree
