"""
Report Editor — a configurable model pass over the finished report, run after
render so a revision round has something concrete to act on. A different model
can provide a more independent opinion; a shared local model keeps setup and
cost low. Evidence checks remain the stronger safeguard in either case.

render.py has zero model calls (deterministic markdown -> HTML, fixed CSS), so
visual/layout complaints can never be acted on by a revision round — there's no
model in that loop to hand feedback to. The system prompt below is written to
keep the editor off that ground entirely and focused on the markdown content
and its structure, which report_assembly.py's writer agent does control.
"""

import json

from llm_clients import call_editor_review

REVIEW_SYSTEM = """You are a rigorous editor reviewing a finished research
report before it reaches the reader. Judge it against its own stated research
contract (intent, report style, depth) — not generic standards; a
decision_guide should lead with concrete options and trade-offs, a
teaching_journey should build one concept at a time, and so on.

Flag two kinds of problems only:
- "content": missing evidence, unsupported or vague claims, a planned section
  that came out thin or was skipped, outdated information, generic
  recommendations that don't actually help someone decide.
- "structure": confusing organization, a section that reads as a wall of text
  where a list or table would actually help, a decision guide that buries its
  recommendations under background instead of leading with them, redundant
  sections.

Do not comment on visual styling, color, or page layout — the report is
rendered by a fixed template outside anyone's control here; only the written
content and its structure can change between rounds. Do not invent new facts
to fix an issue yourself — you are not doing new research, you are pointing at
what a future research pass needs to find or fix.

For every issue, quote the exact sentence or passage verbatim from the report
supplied — copy it exactly, do not paraphrase — so it's unambiguous which
passage you mean.

Surface only issues that would meaningfully change the report if fixed. Don't
pad the list with minor nitpicks just to have more to say.

Respond as JSON: {"issues": [{"category": "content"|"structure", "severity":
"high"|"medium"|"low", "area": "...", "quoted_excerpt": "...", "problem": "...",
"fix_direction": "..."}], "overall_assessment": "1-2 sentences"}"""


def review_report(config, topic: str, user_goals: str, research_contract: dict,
                  tree_outline: list[str], final_report_md: str,
                  citations_report: list[dict], currency_report: list[dict]) -> dict:
    """Returns {"issues": [...], "overall_assessment": str}. Each issue also
    gets a sequential "id" assigned here, same convention as critique.py."""
    plan_text = "\n".join(f"- {line}" for line in tree_outline) or "(no plan captured)"
    already_flagged = "\n".join(
        f"- {c['claim']}: {c['verdict']} — {c.get('reasoning', '')}"
        for c in citations_report if c.get("verdict") in ("uncertain", "failed")
    ) or "None."
    availability_flags = "\n".join(
        f"- {item['name']}: {item['status']} — {item['summary']}"
        for item in currency_report if item.get("status") != "active"
    ) or "None."

    user_message = (
        f"Original topic: {topic}\n\n"
        f"Research contract:\n{json.dumps(research_contract)}\n\n"
        f"Original reader intake:\n{user_goals}\n\n"
        f"Planned coverage:\n{plan_text}\n\n"
        "Already flagged as uncertain/failed by the citations check (don't just "
        f"repeat these — go further or look elsewhere):\n{already_flagged}\n\n"
        f"Availability flags:\n{availability_flags}\n\n"
        f"Full report as delivered to the reader:\n{final_report_md}"
    )
    reply = call_editor_review(config, REVIEW_SYSTEM, user_message)

    # Deliberately do not fall back to an empty list on a parse failure. That
    # would look identical to "the editor found no issues" and could silently
    # skip the revision loop. A truncated or malformed provider response is a
    # run failure, not a quiet "no issues."
    try:
        start = reply.index("{")
        end = reply.rindex("}") + 1
        result = json.loads(reply[start:end])
    except (ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Report Editor response did not parse as JSON ({exc}). "
            f"Raw reply (last 500 chars): {reply[-500:]!r}"
        ) from exc

    issues = result.get("issues", [])
    for i, item in enumerate(issues):
        item["id"] = i + 1
    return {"issues": issues, "overall_assessment": result.get("overall_assessment", "")}


def format_feedback_for_intake(review: dict, round_num: int) -> str:
    """Turns the editor's high/medium-severity issues into the same
    assistant/user transcript shape main.py's run_intake() and server.py's
    intake handler already produce, so spec_agent_a.draft_breakdown_and_plan()
    sees it exactly like real intake answers on the next round.

    Low-severity issues are surfaced to the reader (see review["issues"]) but
    deliberately excluded here — keeps the revision round focused on what
    actually matters instead of chasing nitpicks. An empty return means
    nothing actionable was found, which the caller treats as "stop revising."
    """
    actionable = [item for item in review.get("issues", []) if item.get("severity") in ("high", "medium")]
    if not actionable:
        return ""
    lines = []
    for item in actionable:
        lines.append(
            f"assistant: [Editorial review — round {round_num}] {item.get('area', '')} "
            f"({item.get('category', '')}, {item.get('severity', '')}): {item.get('problem', '')} "
            f"Example from the report: \"{item.get('quoted_excerpt', '')}\""
        )
        lines.append(f"user: {item.get('fix_direction', '')}")
    return "\n".join(lines)
