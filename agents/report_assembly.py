"""
Report Assembly — writes the report section by section off the finished tree,
simplest concepts first, then a closing "Confidence & gaps" section built from
the citations report and whatever the human declined to chase at the checkpoint
(engineering-plan.md §6, borrowed from Anthropic's "Deep researcher" template).
"""

import re

from llm_clients import call_llm
from typing import Optional
from agents.currency import check_candidate

SECTION_SYSTEM = """Write one section of a long-form research report using only
the supplied tree findings. Match the research contract given in the user
message. Cite factual claims with the exact numbered sources supplied. Be
skeptical: explain conflicts and uncertainty rather than smoothing them away.
Output markdown headed with a "##" line. Do not write a Sources or References
section; it is appended automatically. Never recommend an item marked INACTIVE,
and disclose when availability is UNCERTAIN. Use valid Markdown: put a blank
line before every list and never leave literal `*` bullet markers inside a
paragraph. For versioned products, never combine generations in one option or
table cell. Prefer a separately verified CURRENT generation. A LEGACY generation
may win on demonstrated fit or value; explain why it beats the successor.
For consumer decisions, write at most 400 words of decision-relevant evidence.
Use the same criteria across options. Do not repeat the opening recommendation
cards or pad with technical background. Separate facts, estimates and assumptions."""

# A slash is a tempting way for a writer to collapse a product line, but it
# removes the exact purchase decision a recommendation report must make. This
# catches forms such as "Sony WH-1000XM5 / XM6" and "Momentum 4 / 5". It is
# deliberately checked on generated prose (not raw search evidence), where the
# ambiguity is harmful to a reader.
MERGED_GENERATION_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9-]*\s+){1,4}[A-Za-z0-9-]*\d+\s*(?:/|&|\band\b)\s*[A-Za-z0-9-]*\d+\b"
)


def merged_generation_references(markdown: str) -> list[str]:
    """Return product-generation shorthand that must be resolved before publish."""
    # Comparisons in prose are legitimate; reject collapsed option labels only.
    return [match.group(0) for line in markdown.splitlines()
            if line.lstrip().startswith(("#", "|"))
            for match in MERGED_GENERATION_RE.finditer(line)]


def _write_without_merged_generations(config, system: str, user_message: str, max_tokens: int) -> str:
    """Ask once for a correction, then fail closed rather than publish ambiguity."""
    body = call_llm(config, system, user_message, max_tokens=max_tokens)
    merged = merged_generation_references(body)
    if not merged:
        return body

    correction = (
        "\n\nYour draft used merged product generations: " + ", ".join(merged) +
        ". Rewrite the complete draft. Treat each generation as a separate product. "
        "Choose using verified fit and value; label older generations explicitly and "
        "explain any reason to prefer them over the successor. "
        "Never use slash, ampersand, or 'and' shorthand to combine product generations."
    )
    body = call_llm(config, system, user_message + correction, max_tokens=max_tokens)
    merged = merged_generation_references(body)
    if merged:
        raise RuntimeError(
            "Report writer returned unresolved product generations after correction: " + ", ".join(merged)
        )
    return body

GAPS_SYSTEM = """Write a closing "## Confidence & gaps" section for a research
report. Summarize, in prose (not a bulleted dump), what the citations check
flagged as uncertain or failed, and what the human declined to have chased down
during review. Be direct about what this report does and doesn't have confidence
in."""

CONTRACT_WRITING_RULES = """
The research contract below overrides generic format examples elsewhere in this
prompt. Match its intent, report style, assumed knowledge, and depth. Never turn
a subject report into a course/resource guide unless the topic explicitly asks
for courses or resources.

For teaching_journey: begin with an everyday idea before its technical name.
Introduce at most one important new concept at a time; explain the problem it
solves and why it matters to the larger story. Do not open with unexplained
jargon, acronyms, or specialist debates. Use a short bridge or recap. Put
optional technical detail under "### Go deeper" after the plain explanation.

For decision_guide: lead with fit and practical trade-offs. A recommendation is
useful only when a reader can tell who it is for, why it fits, its meaningful
downside, and whether it is currently actionable. Do not bury concrete options
under generic background or logistics. For practical_plan: lead with sequence,
logistics, and alternatives. For expert_briefing: lead with
the conclusion, changes, evidence, and uncertainty. For comparison: use the
same criteria for every option.
"""



RECOMMENDATION_SHORTLIST_SYSTEM = """Write a concise personal decision brief using
ONLY the supplied evidence and checks. Start with ## My pick, name one exact
option as a ### heading and explain why it fits the user's specific needs.
Use **Why it fits:**, **The trade-off:**, **Checked details:** and **Next step:**.
Then ## Choose differently if with at most two distinct alternatives, each a
### heading and the concrete condition that makes it preferable. Every ### heading
must contain ONLY the exact option name, no numbering, labels or description.
Finish with ## Assumptions to confirm: short, explicit assumptions and unresolved
facts that could change the decision. If constraints or evidence are inadequate,
say the options are provisional rather than claiming a confident winner.
Keep the entire brief under 600 words. Cite factual claims with supplied numbers.
Next steps may link ONLY to supplied URLs; never invent retailer or booking links.
For shopping: separate generations, compare current value, compatibility and
prices with dates; older can win if justified. For dining: distinguish operating
hours from available tables; include location, spend estimate and menu fit.
For travel: distinguish estimates from live quotes, include origin/date assumptions
and realistic travel time. Never claim bookings or purchases have been made.
Every headline option needs its own availability check. If absent, explicitly
label it NOT CHECKED. INACTIVE options must not be recommended. UNCERTAIN checks
must stay uncertain. Source support alone is not a live availability guarantee.
Do not add a Sources section; it is appended automatically."""


def add_check_sources(sources, checks):
    sources = list(sources)
    seen = {url for _, url in sources}
    for item in checks:
        for source in item.get("sources", []):
            url = source.get("url", "")
            if url and url not in seen:
                sources.append((source.get("title") or item["name"], url))
                seen.add(url)
    return sources


def write_section(config, topic: str, breakdown: str, branch_name: str, branch_leaves_text: str, sources: list,
                  currency_report: list[dict], research_contract: dict) -> str:
    """sources: ordered list of (title, url) tuples, deduplicated by url — see
    write_all_sections. Numbered here (1-indexed) and handed to the model as a
    closed set it must cite from, rather than letting it invent its own [n]
    numbering with nothing behind it (the original bug — 36 dangling citation
    markers across a real run, zero source lists anywhere, every one pointing
    at nothing)."""
    sources = add_check_sources(sources, currency_report)
    sources_block = "\n".join(f"[{i}] {title} — {url}" for i, (title, url) in enumerate(sources, start=1)) or "(none)"
    user_message = (
        f"Report topic: {topic}\n\nResearch contract:\n{research_contract}\n\n{CONTRACT_WRITING_RULES}\n\nReader's actual stated goal and context:\n{breakdown}\n\n"
        f"Section: {branch_name}\n\n"
        f"Findings for this section:\n{branch_leaves_text}\n\n"
        f"Numbered source list — cite using these exact numbers:\n{sources_block}\n\n"
        "Current availability checks (performed after research; obey these over older source mentions):\n"
        + "\n".join(
            f"- {item['name']}: {item['status'].upper()} / {item.get('generation_status', 'unknown').upper()} "
            f"— {item['summary']}"
            + (f" Successor: {item['successor']}." if item.get('successor') else "")
            for item in currency_report
        )
    )
    body = _write_without_merged_generations(config, SECTION_SYSTEM, user_message, max_tokens=1500)

    if sources:
        sources_md = "\n".join(f"{i}. [{title}]({url})" for i, (title, url) in enumerate(sources, start=1))
        body = body.rstrip() + "\n\n### Sources\n" + sources_md
    return body


def write_confidence_and_gaps(config, citations_report: list[dict], rejected_items: list[dict],
                              currency_report: list[dict]) -> str:
    flagged = [c for c in citations_report if c.get("verdict") in ("uncertain", "failed")]
    flagged_text = "\n".join(f"- {c['claim']}: {c['verdict']} — {c['reasoning']}" for c in flagged) or "None."
    rejected_text = "\n".join(f"- {r['area']}: {r['why']}" for r in rejected_items) or "None."
    availability_flags = [
        f"- {item['name']}: {item['status']} — {item['summary']}"
        for item in currency_report if item.get("status") != "active"
    ]
    availability_text = "\n".join(availability_flags) or "None."
    user_message = (f"Citations flagged:\n{flagged_text}\n\nDeclined at human checkpoint:\n{rejected_text}"
                    f"\n\nAvailability checks that need disclosure:\n{availability_text}\n\n"
                    "Important: zero citation flags is not proof that every claim is certain or every source is "
                    "equally strong. Do not claim that there are no uncertainties. State the limits of the "
                    "evidence and time-sensitive information plainly.")
    return call_llm(config, GAPS_SYSTEM, user_message, max_tokens=600)


def write_recommendation_shortlist(config, topic: str, breakdown: str, tree, currency_report: list[dict]) -> str:
    """Write the action-first opening for recommendation reports.

    The detailed sections retain the full reasoning. This deliberately small,
    separately sourced opening answers the question a reader has before they
    are willing to read the analysis: "Which option should I actually choose?"
    """
    leaves = tree.all_leaves_with_path()
    findings_text = "\n".join(
        f"- [{' > '.join(path)}] {leaf.text or leaf.segment_text} "
        f"(source: {leaf.source_title}, {leaf.source_url})"
        for path, leaf in leaves
    )[:35_000] or "(no findings captured)"

    sources, seen_urls = [], set()
    for _path, leaf in leaves:
        if leaf.source_url and leaf.source_url not in seen_urls:
            seen_urls.add(leaf.source_url)
            sources.append((leaf.source_title or leaf.source_url, leaf.source_url))
    sources = add_check_sources(sources, currency_report)
    sources_block = "\n".join(
        f"[{index}] {title} — {url}" for index, (title, url) in enumerate(sources, start=1)
    ) or "(none)"
    availability = "\n".join(
        f"- {item['name']}: {item['status'].upper()} / {item.get('generation_status', 'unknown').upper()} "
        f"as of {item.get('checked_date', 'today')} — {item['summary']}"
        + (f" Successor: {item['successor']}." if item.get('successor') else "")
        for item in currency_report
    ) or "No separate availability checks were captured."
    body = _write_without_merged_generations(
        config,
        RECOMMENDATION_SHORTLIST_SYSTEM,
        f"Decision: {topic}\n\nUser context:\n{breakdown}\n\nEvidence:\n{findings_text}\n\n"
        f"Availability checks:\n{availability}\n\nNumbered source list — cite only these:\n{sources_block}",
        1800,
    )
    names = re.findall(r"^### (.+)$", body, re.M)
    checked = {item["name"].casefold() for item in currency_report}
    missing = [name.strip().strip("*") for name in names if name.strip().strip("*").casefold() not in checked]
    if len(names) > 3:
        raise RuntimeError("Decision brief exceeded three options; cannot verify an unbounded shortlist.")
    if missing:
        checks = list(currency_report)
        kind = "restaurant" if "Consumer experience: dining" in breakdown else "product" if "Consumer experience: shopping" in breakdown else "other"
        checks.extend(check_candidate(config, {"name": name, "kind": kind, "location_or_context": topic}) for name in missing)
        sources = add_check_sources(sources, checks)
        sources_block = "\n".join(f"[{i}] {title} — {url}" for i, (title, url) in enumerate(sources, 1))
        import json
        body = _write_without_merged_generations(config, RECOMMENDATION_SHORTLIST_SYSTEM,
            f"Decision: {topic}\nUser context: {breakdown}\nEvidence:\n{findings_text}\n"
            f"Checks:\n{json.dumps(checks)}\nNumbered sources:\n{sources_block}\n"
            "Use ONLY exact option names from these checks. Exclude inactive options; keep uncertainty visible.", 1800)
        checked = {item["name"].casefold() for item in checks}
        if any(name.strip().strip("*").casefold() not in checked for name in re.findall(r"^### (.+)$", body, re.M)):
            raise RuntimeError("The decision brief introduced an unchecked option after verification.")
    if sources:
        sources_md = "\n".join(f"{index}. [{title}]({url})" for index, (title, url) in enumerate(sources, start=1))
        body = body.rstrip() + "\n\n### Sources\n" + sources_md
    return body


def write_all_sections(config, topic: str, breakdown: str, tree, currency_report: list[dict], research_contract: dict) -> dict:
    """Returns {branch_name: written_section_markdown}. Split out from final
    assembly so the Citations Agent can check against these BEFORE the
    "Confidence & gaps" section is written — that section needs real citation
    verdicts, which don't exist until after this step runs.

    Was reading only node.leaves — the leaves attached DIRECTLY to the
    top-level branch. Tree Insertion routinely organizes real content into
    sub-branches (that's most of what it does — see tree_insertion.py's
    "new_branch" action), so a top-level node's own .leaves is very often
    empty even when the branch has dozens of real findings underneath it.
    Confirmed live: a run had 0 direct leaves but 20+ leaves across 5
    sub-branches on one section, and the written section correctly (if
    uselessly) reported "no findings captured" — not a hallucination, a true
    report on the wrong, incomplete data it was actually given. Fixed by
    walking the whole subtree, same as citation sampling already does."""
    sections = {}
    for name, node in tree.root.children.items():
        all_leaves = tree.all_leaves_with_path(node, path=(name,))
        leaves_text = "\n".join(
            f"- [{' > '.join(path)}] {l.text or l.segment_text} (source: {l.source_title}, {l.source_url})"
            for path, l in all_leaves
        ) or "(no findings captured for this branch)"

        # Dedupe by URL, preserve first-seen order — this is the list write_section
        # numbers and cites from, and the list appended as a real "### Sources"
        # block afterward (in code, not trusted to the model to transcribe).
        seen_urls = set()
        sources = []
        for _path, l in all_leaves:
            if l.source_url and l.source_url not in seen_urls:
                seen_urls.add(l.source_url)
                sources.append((l.source_title or l.source_url, l.source_url))

        sections[name] = write_section(config, topic, breakdown, name, leaves_text, sources, currency_report, research_contract)
    return sections


def assemble_final(topic: str, sections: dict, gaps_section: str, research_contract: Optional[dict] = None,
                   recommendation_shortlist: str = "") -> str:
    header = f"# {topic}\n\n"
    if (research_contract or {}).get("report_style") == "teaching_journey":
        header += "## The story at a glance\n\nThis guide starts with the simplest idea needed, then builds one step at a time. Technical details appear only after the main idea is clear.\n\n"
    if recommendation_shortlist:
        header += recommendation_shortlist.rstrip() + "\n\n"
        return (header + '<details markdown="1">\n<summary>See the research and comparisons</summary>\n\n'
                + "\n\n".join(sections.values()) + "\n\n" + gaps_section + "\n\n</details>\n")
    return header + "\n\n".join(sections.values()) + "\n\n" + gaps_section
