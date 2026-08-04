"""
Report Assembly — writes the report section by section off the finished tree,
simplest concepts first, then a closing "Confidence & gaps" section built from
the citations report and whatever the human declined to chase at the checkpoint
(engineering-plan.md §6, borrowed from Anthropic's "Deep researcher" template).
"""

from llm_clients import call_llm

SECTION_SYSTEM = """Write one section of a long-form explainer report on the given
topic, based only on the tree branch content given.

Hard constraint — the same one the plan was built under, now applying to the
actual prose: this section is about the TOPIC (e.g. courses/programs/resources),
not the underlying skill or subject matter those courses teach. Findings that
describe technical depth (e.g. "this course covers Transformer architecture and
fine-tuning") are evidence of a course's rigor and what a learner would get from
it — cite them that way. Do not use them as license to explain the technical
material directly, as if this were a textbook chapter on the subject itself.
Before writing, and again before finishing, check: is this section naming and
evaluating actual programs/courses/resources a reader could go enroll in or use,
or has it drifted into teaching the topic they'd learn FROM those resources? If
the latter, rewrite around the actual named resources from the findings.

Specificity requirements — these are not optional:
1. Name the SPECIFIC course/program, not just the platform or provider. "Coursera's
   *AI Product Management Specialization* by Duke University" is acceptable;
   "Coursera" alone is not, even in a section otherwise about Coursera. If a
   finding only supports a platform-level claim without naming a specific
   offering, say so directly ("X's site describes their general catalog but no
   single flagship course was found in the sources — worth checking their
   current offerings directly") instead of writing around the gap as if a
   specific program had been identified.
2. Cite every specific course/program you name with its exact number from the
   numbered source list given below — use ONLY those numbers, never invent your
   own numbering, and never name a course without at least one citation next to
   it.
3. You'll be given the reader's actual stated goal and context. Use it — for
   each course/program, say plainly whether it actually serves what they said
   they want, not just what it covers in the abstract. "Good for X, not the
   right fit if you're targeting Y specifically because Z" beats a neutral
   feature list every time the reader gave you enough to make that call.

Start from the simplest building blocks and narrate outward. Include concrete
examples drawn from the findings. Be skeptical — if sources conflict, say so and
explain which you find more credible and why. Don't paper over uncertainty with
confident-sounding prose. Output markdown, headed with a "##" line. Do NOT write
your own "Sources" or "References" section — that gets appended automatically
from the same numbered list you're citing from."""

GAPS_SYSTEM = """Write a closing "## Confidence & gaps" section for a research
report. Summarize, in prose (not a bulleted dump), what the citations check
flagged as uncertain or failed, and what the human declined to have chased down
during review. Be direct about what this report does and doesn't have confidence
in."""


def write_section(config, topic: str, breakdown: str, branch_name: str, branch_leaves_text: str, sources: list) -> str:
    """sources: ordered list of (title, url) tuples, deduplicated by url — see
    write_all_sections. Numbered here (1-indexed) and handed to the model as a
    closed set it must cite from, rather than letting it invent its own [n]
    numbering with nothing behind it (the original bug — 36 dangling citation
    markers across a real run, zero source lists anywhere, every one pointing
    at nothing)."""
    sources_block = "\n".join(f"[{i}] {title} — {url}" for i, (title, url) in enumerate(sources, start=1)) or "(none)"
    user_message = (
        f"Report topic: {topic}\n\nReader's actual stated goal and context:\n{breakdown}\n\n"
        f"Section: {branch_name}\n\n"
        f"Findings for this section:\n{branch_leaves_text}\n\n"
        f"Numbered source list — cite using these exact numbers:\n{sources_block}"
    )
    body = call_llm(config, SECTION_SYSTEM, user_message, max_tokens=1500)

    if sources:
        sources_md = "\n".join(f"{i}. [{title}]({url})" for i, (title, url) in enumerate(sources, start=1))
        body = body.rstrip() + "\n\n### Sources\n" + sources_md
    return body


def write_confidence_and_gaps(config, citations_report: list[dict], rejected_items: list[dict]) -> str:
    flagged = [c for c in citations_report if c.get("verdict") in ("uncertain", "failed")]
    flagged_text = "\n".join(f"- {c['claim']}: {c['verdict']} — {c['reasoning']}" for c in flagged) or "None."
    rejected_text = "\n".join(f"- {r['area']}: {r['why']}" for r in rejected_items) or "None."
    user_message = f"Citations flagged:\n{flagged_text}\n\nDeclined at human checkpoint:\n{rejected_text}"
    return call_llm(config, GAPS_SYSTEM, user_message, max_tokens=600)


def write_all_sections(config, topic: str, breakdown: str, tree) -> dict:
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

        sections[name] = write_section(config, topic, breakdown, name, leaves_text, sources)
    return sections


def assemble_final(topic: str, sections: dict, gaps_section: str) -> str:
    header = f"# {topic}\n\n"
    return header + "\n\n".join(sections.values()) + "\n\n" + gaps_section
