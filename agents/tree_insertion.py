"""
Tree Insertion — runs inline right after each branch's search batch, not a
separately named agent per the original spec. Decides, per finding, whether it
fits an existing leaf/branch or needs a new one. Always Claude/Gemini via
call_llm (reasoning-heavy), never the search provider.

Also assigns each finding's confidence score. Originally this came straight
from Gemini's groundingSupports.confidenceScores, but that field is None on
every response as of this pass (live-tested — see chat log, not a parsing
bug, the field is genuinely unpopulated) — Google appears to have deprecated
it. The whole confidence-floor/weighted-sampling design in citations.py and
engineering-plan.md §6/§10 depends on a real signal existing, so this agent
now provides one itself as part of its placement judgment, replacing the dead
API field rather than silently defaulting everything to a fake 0.5.
"""

import json

from llm_clients import call_llm

INSERT_SYSTEM = """You place new findings into a growing knowledge tree. For each
finding, decide: does it belong under an existing branch as a new leaf, does it
need a new sub-branch, does it duplicate something already in the tree (insert
nothing), or does it violate an explicit scope constraint given to you (insert
nothing — this is a second check, in case the search itself surfaced something
it was told to avoid)? Also judge how well-supported the finding actually is — a
confidence score from 0.0 to 1.0, based on: is this a specific, checkable claim
or a vague generalization; does the source title look like a primary/official
source or a forum/aggregator; is the finding's source distinct or does it read
like it was already covered by an existing leaf in the tree, restated. Respond
as JSON, a list with one object per finding:
[{"finding_index": 0, "action": "leaf"|"new_branch"|"skip_duplicate"|"skip_excluded",
  "path": ["Branch", "Sub-branch"], "confidence": 0.8, "reasoning": "one sentence"}]
Keep the tree at most 3 levels deep. path is the branch path the finding should
land under (a new sub-branch name goes at the end of path for "new_branch")."""


def decide_placements(config, branch: str, current_outline: str, findings: list[dict], constraints: str = "") -> list[dict]:
    if not findings:
        return []
    findings_text = "\n".join(
        f"{i}. {f['segment_text']} (source: {f['source_title']})"
        for i, f in enumerate(findings)
    )
    constraints_block = f"\nScope constraints — use skip_excluded for anything that violates these:\n{constraints}\n" if constraints else ""
    user_message = (
        f"Branch this search was targeting: {branch}\n\n"
        f"Current tree outline:\n{current_outline}\n"
        f"{constraints_block}\n"
        f"New findings this round:\n{findings_text}\n\nDecide placement for each."
    )
    reply = call_llm(config, INSERT_SYSTEM, user_message, extended_thinking=True, max_tokens=2048)

    try:
        start = reply.index("[")
        end = reply.rindex("]") + 1
        decisions = json.loads(reply[start:end])
    except (ValueError, json.JSONDecodeError):
        # Fall back to inserting everything under the branch itself rather than
        # dropping findings silently on a parse failure.
        decisions = [
            {"finding_index": i, "action": "leaf", "path": [branch], "confidence": 0.5,
             "reasoning": "fallback: parse failure"}
            for i in range(len(findings))
        ]
    return decisions
