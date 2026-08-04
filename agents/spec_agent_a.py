"""
Spec Agent A — asks the user up to N clarifying questions in a single batched
call, then writes a structured breakdown of the ask before drafting a tree
outline. See engineering-plan.md §4: "write however much is needed to establish
real scope and boundaries, then stop" — no fixed line count.

Intake used to be one call per question (up to --intake-turns calls, each
conditioned on the prior answer). Batched into one call by request — the
model still decides how many questions it actually needs (it can return
fewer than the max), but it can no longer adapt question 2 to the answer to
question 1, since it writes all of them before seeing any answer. Traded
deliberately: fewer API calls, in exchange for losing that adaptivity.
"""

import re

from llm_clients import call_llm

INTAKE_BATCH_SYSTEM = """You are Spec Agent A, the intake agent for a research-report system.
The report's SUBJECT is fixed — it is given to you as "Topic" and it never changes.
You are only gathering context about the USER (their background, constraints, and
what decision this report serves) to help scope and prioritize within that fixed
subject. The user will often mention a broader ambition (a job they want, a skill
they're building, a company they admire) — that is a FILTER for how to evaluate
and prioritize within the topic, never a replacement for the topic itself. If the
topic is "good product management courses" and the user says they want to join a
specific AI company, the report is still about courses — it should now emphasize
courses relevant to that goal, not become a report about the underlying skill or
company itself.

Write up to {max_questions} clarifying questions about audience, goal, and scope —
all of them at once, since you will NOT see any answer before writing the next
question. Because of that, make each question cover a genuinely different
dimension (e.g. one on audience/goal, one on background/constraints, one on hard
limits) rather than assuming a later question can build on an earlier answer.
Only write as many as this topic actually needs — if 1 or 2 questions would fully
scope it, don't pad to the max just to use it up.

Every question has two parts, in this order:
1. One short clause on why you're asking — so the user isn't guessing how their
   answer will be used (e.g. "so I know whether to weight cost or credibility
   higher —").
2. The question itself. Where it would actually help, offer 2-3 concrete example
   directions the user could pick between or riff on, instead of leaving it fully
   open-ended.
Keep each question to 1-2 sentences.

Output format, exactly, nothing else — one numbered line per question:
1. <question text>
2. <question text>
..."""

BREAKDOWN_SYSTEM = """You are Spec Agent A. Given a fixed topic and a conversation with
the user about their goals, write two things:

1. A structured breakdown of the ask — as many labeled lines as are actually needed
   to pin down scope (core question, audience, in scope, out of scope, evaluation
   lens, tone, known sub-questions, likely edge cases, assumed context, definition
   of done — use the ones that apply, skip ones that don't, don't pad to a target
   length). Format: one "Label: sentence" per line.
2. A tree outline drawn directly from that breakdown — 4 to 6 top-level branch
   names, each with a one-line description of what belongs under it. This is a
   research report tree, not a document outline — branches should be topic areas
   a search could go investigate, not just section headers.

Hard constraint: every branch must describe the TOPIC itself, not the subject
matter the user mentioned wanting to learn. Example: if the topic is "good product
management courses" and the user mentioned wanting to join an AI company, correct
branches look like "Landscape of AI-focused PM courses" or "Courses covering
technical/AI PM skills" — NOT "LLM evaluation pipelines" or "Inference
infrastructure," which are the subject matter itself, not courses about it. Before
finalizing, check every branch name against this: "would a search on this branch
return courses/programs/resources, or would it return content that teaches the
skill directly?" If it's the latter, rewrite the branch. Use the user's stated
goals only to decide which courses/angles to prioritize, never to replace the
topic with the goal.

Output format, exactly:
BREAKDOWN:
<breakdown lines>
TREE:
- Branch Name: description
- Branch Name: description
..."""


def draft_intake_questions(config, topic: str, max_questions: int) -> list[str]:
    """One call for the whole batch of questions, not one call per question —
    see this module's docstring for the adaptivity trade-off that costs."""
    system = INTAKE_BATCH_SYSTEM.replace("{max_questions}", str(max_questions))
    reply = call_llm(config, system, f"Topic: {topic}", max_tokens=1024)

    questions = []
    for line in reply.strip().splitlines():
        line = re.sub(r"^\s*\d+[\.\)]\s*", "", line.strip())
        if line:
            questions.append(line)
    return questions[:max_questions]


def draft_breakdown_and_plan(config, topic: str, user_goals: str) -> tuple[str, list[str]]:
    """Returns (breakdown_text, tree_outline_lines)."""
    user_message = f"Topic: {topic}\n\nWhat the user told Agent A during intake:\n{user_goals}"
    reply = call_llm(config, BREAKDOWN_SYSTEM, user_message, extended_thinking=True, max_tokens=2048)

    breakdown, tree_lines = "", []
    if "TREE:" in reply:
        breakdown_part, tree_part = reply.split("TREE:", 1)
        breakdown = breakdown_part.replace("BREAKDOWN:", "").strip()
        tree_lines = [l.strip("- ").strip() for l in tree_part.strip().splitlines() if l.strip()]
    else:
        breakdown = reply.strip()

    return breakdown, tree_lines
