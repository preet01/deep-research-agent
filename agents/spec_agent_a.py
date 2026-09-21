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

import json
import re
from typing import Optional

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

INTAKE_OPTIONS_SYSTEM = """You are the intake architect for a research system.
First understand what the person is trying to accomplish, then ask only questions
whose answers would materially change the research or final format.

Classify intent as exactly one of: "learning", "recommendation", "planning",
"comparison", "briefing", "investigation", or "general". The Topic is fixed;
never replace it with a related goal.

Choose report_style: learning="teaching_journey", recommendation="decision_guide",
planning="practical_plan", comparison="comparison", briefing="expert_briefing",
and investigation/general="research_guide".

For learning, ask about starting point and depth only when unclear. Do not ask
that for restaurant, shopping, or travel recommendations. For recommendations,
ask about constraints such as location, occasion, budget, or exclusions. For
planning, ask about time, people, budget, pace, and constraints. Do not repeat
information already supplied. It is valid to ask no questions when good defaults
are clear.

For consumer decisions, ask only for missing information that could change the
choice. Use saved preferences as defaults; the current request wins. Start with
the decision driver — the outcome, trade-off, or constraint most likely to
change the recommendation — rather than a vague request for preferences.

Make the questions feel like a helpful conversation, not a form. Each question
must name why the answer matters to the decision in plain language and offer
answers that are real, mutually distinct directions. Never ask boilerplate such
as "What is your budget?" or "What are your preferences?" in isolation.

Use these domain patterns when the detail is missing:
- Shopping: intended use, a realistic spending ceiling, then a decisive
  must-have or deal-breaker. Example: "What should these headphones be best at
  for you?" rather than "What features do you want?"
- Dining: neighborhood or travel radius, occasion/party, then food, atmosphere,
  or price level that would make the evening work. Do not ask for facts already
  in the request.
- Travel: departure point and dates/flexibility when absent, then travel style,
  group needs, or total-trip budget only if those would meaningfully change the
  destination. Do not turn a simple getaway into a long planning questionnaire.

Location for dining and origin/date flexibility for travel are material facts to
clarify, not invent. Group essential questions into this one brief intake. It
is valid to ask no questions when a useful, well-supported default is clear.

Return up to {max_questions} questions. Every question has 2-4 short, concrete
choices; the interface adds "Write my own", so do not add an other option.
Phrase question text as one warm, specific sentence. Choices should be concise
enough to scan, and each should represent a meaningful recommendation path.

Return only valid JSON in this exact shape:
{"intent":"learning","report_style":"teaching_journey","assumed_knowledge":"new|some_basics|experienced|not_applicable","depth":"quick|guided|deep","questions":[{"field":"starting_point","question":"one concise question","options":["choice 1","choice 2"]}]}
"""

BREAKDOWN_SYSTEM = """You are Spec Agent A. Given a fixed topic, a research contract, and a conversation with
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

Hard constraint: every branch must serve the Topic and the research contract.
Do not import a format from another domain. For learning, branches must form a
prerequisite-aware sequence: begin with the simplest idea needed, then move
through the next problem or change, and reserve specialist debates for later.
For recommendations, branches should support a decision: prioritize concrete
options, fit, constraints, and current availability. Do not make generic
logistics the first or largest branch unless the user specifically asks for it.
For consumer decisions, organize around candidates, decisive trade-offs, and
feasibility. Do not preselect familiar product generations before searching.
Carry consumer category policy and user constraints into the breakdown so every
search receives them. Exclude criteria that cannot affect the choice.
For plans, they should support practical action. Do not create a "courses" or "resources" section unless
the Topic itself asks for courses or resources.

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


def draft_research_contract(config, topic: str, max_questions: int) -> dict:
    """Classify the request and draft only the intake needed for that intent."""
    reply = call_llm(
        config,
        INTAKE_OPTIONS_SYSTEM.replace("{max_questions}", str(max_questions)),
        f"Topic: {topic}",
        max_tokens=1024,
    )
    try:
        start, end = reply.find("{"), reply.rfind("}")
        payload = json.loads(reply[start:end + 1])
    except (json.JSONDecodeError, TypeError):
        return {"intent": "general", "report_style": "research_guide", "assumed_knowledge": "not_applicable", "depth": "guided", "questions": []}

    questions = []
    for item in payload.get("questions", []):
        if not isinstance(item, dict):
            continue
        question = item.get("question")
        options = item.get("options")
        field = item.get("field")
        if not isinstance(question, str) or not isinstance(options, list):
            continue
        cleaned_options = [option.strip() for option in options if isinstance(option, str) and option.strip()]
        if question.strip() and 2 <= len(cleaned_options) <= 4:
            questions.append({
                "field": field.strip() if isinstance(field, str) and field.strip() else f"answer_{len(questions) + 1}",
                "question": question.strip(), "options": cleaned_options,
            })
    intent = payload.get("intent")
    style = payload.get("report_style")
    knowledge = payload.get("assumed_knowledge")
    depth = payload.get("depth")
    return {
        "intent": intent if intent in {"learning", "recommendation", "planning", "comparison", "briefing", "investigation", "general"} else "general",
        "report_style": style if style in {"teaching_journey", "decision_guide", "practical_plan", "comparison", "expert_briefing", "research_guide"} else "research_guide",
        "assumed_knowledge": knowledge if knowledge in {"new", "some_basics", "experienced", "not_applicable"} else "not_applicable",
        "depth": depth if depth in {"quick", "guided", "deep"} else "guided",
        "questions": questions[:max_questions],
    }


def draft_intake_choices(config, topic: str, max_questions: int) -> list[dict]:
    """Backward-compatible question-only view used by the command-line flow."""
    return draft_research_contract(config, topic, max_questions)["questions"]


def draft_breakdown_and_plan(config, topic: str, user_goals: str, research_contract: Optional[dict] = None) -> tuple[str, list[str]]:
    """Returns (breakdown_text, tree_outline_lines)."""
    contract_text = json.dumps(research_contract or {"intent": "general", "report_style": "research_guide"})
    user_message = f"Topic: {topic}\n\nResearch contract:\n{contract_text}\n\nWhat the user told Agent A during intake:\n{user_goals}"
    reply = call_llm(config, BREAKDOWN_SYSTEM, user_message, extended_thinking=True, max_tokens=2048)

    breakdown, tree_lines = "", []
    if "TREE:" in reply:
        breakdown_part, tree_part = reply.split("TREE:", 1)
        breakdown = breakdown_part.replace("BREAKDOWN:", "").strip()
        tree_lines = [l.strip("- ").strip() for l in tree_part.strip().splitlines() if l.strip()]
    else:
        breakdown = reply.strip()

    return breakdown, tree_lines
