"""Critique Agent — compares the finished tree against the plan, weighted by long-term memory."""

import json

from llm_clients import call_llm
import memory

CRITIQUE_SYSTEM = """Compare the research tree against the original plan. List gaps —
places the plan promised coverage the tree doesn't have, or places a claim rests on
thin/single-source evidence.

Surface 0 to 6 gaps — the most consequential ones for this specific topic. Don't
pad the list with minor nitpicks just to hit a number, and don't skip a real gap
to stay under 6.

For consumer decisions, flag only missing facts that could change the choice
or make it unusable: constraints, price, compatibility, timing, location or
availability. More background is not a goal. Return [] when adequately supported.

Each field has a job; write it so a reader who has never seen the tree can
understand the gap without re-reading the whole report:
- "area": name it in terms specific to this topic and this tree — never a generic
  label that could describe a gap in any report on any subject.
- "why": 1-2 sentences. Say what specifically is thin or missing, and why it
  matters for THIS topic given what the plan promised — not a boilerplate reason
  that would apply to any report ("more sources would help" is not acceptable;
  "the only source backing the pricing claim is a single 2023 blog post, and
  pricing is exactly the kind of thing that goes stale" is).
- "missing": 1-2 sentences, specific enough that a search agent could act on it
  directly without asking a follow-up question — name the kind of source or fact
  that would close the gap, not just "needs more detail."
Neither field should run past 2 sentences — depth comes from specificity, not length.

For each gap, weigh its priority using the memory summary provided: critique types
with a high historical approval rate should be flagged as "elevated" priority;
types historically rejected as unnecessary should default to "low" priority unless
this instance looks unusually strong. Respond as JSON: [{"area": "...", "why":
"...", "missing": "...", "critique_type": "pricing"|"stat-source"|"coverage"|
"tree-error", "priority": "elevated"|"standard"|"low"}]"""


def run_critique(config, topic: str, plan_outline: list[str], tree_outline: str,
                 evidence_summary: str = "") -> list[dict]:
    memory_summary = memory.load_critique_summary()
    plan_text = "\n".join(f"- {l}" for l in plan_outline)
    user_message = (
        f"Topic: {topic}\n\nOriginal plan:\n{plan_text}\n\nCurrent tree:\n{tree_outline}\n\n"
        f"Collected evidence with provenance:\n{evidence_summary or '(none)'}\n\n"
        f"{memory_summary}"
    )
    reply = call_llm(config, CRITIQUE_SYSTEM, user_message, extended_thinking=True, max_tokens=2048)

    try:
        start = reply.index("[")
        end = reply.rindex("]") + 1
        items = json.loads(reply[start:end])
    except (ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "Coverage review returned invalid structured output; treating it as an error "
            f"instead of silently reporting no gaps. Last response: {reply[-500:]!r}"
        ) from exc

    for i, item in enumerate(items):
        item["id"] = i + 1
    return items
