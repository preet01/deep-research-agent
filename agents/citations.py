"""
Citations Agent — drift-check, not from-scratch verification (engineering-plan.md
§6). Compares what actually got WRITTEN in the report's prose against the
grounding segment stored on the source leaf. Sampling is weighted toward leaves
below the confidence floor (0.75, decided §10).

Must run AFTER report_assembly writes the sections, not before — checking a
leaf's own segment_text against itself (the original bug here) is a tautology
that can never catch drift, since drift is introduced BY write_section's
paraphrasing. graph.py's node_report_assembly was reordered to write sections
first, then run this check against the actual written section text, then write
the "Confidence & gaps" section last, using the real verdicts.

The optional full-page web_fetch deep-check (llm_clients.call_claude_web_fetch)
is NOT wired in here yet — see that function's docstring for why. This version
checks against the stored segment only, which is still a real drift-check, just
not the "fetch the whole page" upgrade.
"""

import json
import random

from llm_clients import call_llm

DRIFT_CHECK_SYSTEM = """You're given several source references (a specific fact, plus
the segment it was grounded in) and the full written sections that were supposed to
incorporate them, numbered to match. For EACH reference, independently: find where —
or whether — that specific fact shows up in its written section, and judge whether
it's still accurately represented. Drift looks like: a vague estimate turned into a
precise-sounding stat, a narrow population generalized to a broader one, a hedge or
caveat dropped, or the fact simply not appearing in the section at all (which itself
is worth flagging, not just drift of wording). Judge each claim purely on its own
reference and section — do not let one claim's verdict influence another's. Respond
as JSON, a list with one object per claim, IN THE SAME ORDER given:
[{"verdict": "verified"|"uncertain"|"failed", "reasoning": "one to two sentences,
name the specific drift found or confirm none was found"}]"""


def sample_leaves(all_leaves_with_path: list, sample_size: int, confidence_floor: float) -> list:
    """all_leaves_with_path: list of (path, Finding). Always returns up to
    sample_size items when that many exist — weights toward below-floor leaves
    first, but backfills from the same pool if there aren't enough "rest"
    leaves to top off with (e.g. when most/all leaves happen to be below the
    floor, which under-sampled silently before this fix).

    Tracks by INDEX, not by `in`/`not in` on the (path, Finding) values — an
    earlier version used value membership, which silently breaks whenever two
    findings happen to be identical in content (not rare — near-duplicate
    search results across rounds are common), since dataclasses compare by
    value: two distinct findings with the same text would be treated as "the
    same one" and wrongly excluded from the backfill pool."""
    n = len(all_leaves_with_path)
    if n == 0:
        return []

    below_floor_idx = [i for i in range(n) if (all_leaves_with_path[i][1].confidence or 1.0) < confidence_floor]
    rest_idx = [i for i in range(n) if i not in below_floor_idx]

    weighted_count = min(len(below_floor_idx), max(1, sample_size // 2))
    chosen = set(random.sample(below_floor_idx, weighted_count)) if below_floor_idx else set()

    remaining_pool = rest_idx if rest_idx else [i for i in below_floor_idx if i not in chosen]
    remaining = sample_size - len(chosen)
    if remaining > 0 and remaining_pool:
        chosen.update(random.sample(remaining_pool, min(remaining, len(remaining_pool))))

    return [all_leaves_with_path[i] for i in sorted(chosen)][:sample_size]


def check_claims_batch(config, claims: list[tuple[str, "Finding"]]) -> list[dict]:
    """claims: list of (section_text, Finding) pairs, in the order verdicts should
    come back in. One call for the whole sample instead of one call per claim —
    each claim still carries its own segment_text and section_text, exactly what a
    single-claim call would have had, so batching costs no information, only the
    N-1 extra round trips. Judged independently per claim by the system prompt's
    own instruction, not free-form, so batching doesn't let claims contaminate
    each other's verdict."""
    if not claims:
        return []
    blocks = [
        f"Claim {i}:\nSource reference — segment (confidence {finding.confidence}) from "
        f"{finding.source_url}:\n{finding.segment_text}\n\n"
        f"Full written section {i} that should incorporate this fact:\n{section_text}"
        for i, (section_text, finding) in enumerate(claims)
    ]
    user_message = "\n\n---\n\n".join(blocks)
    reply = call_llm(config, DRIFT_CHECK_SYSTEM, user_message, max_tokens=512 * len(claims))

    try:
        start = reply.index("[")
        end = reply.rindex("]") + 1
        verdicts = json.loads(reply[start:end])
    except (ValueError, json.JSONDecodeError):
        verdicts = []

    # Same "don't drop things silently on a parse failure" principle as the rest of
    # this codebase — pad out any missing verdicts rather than losing claims.
    while len(verdicts) < len(claims):
        verdicts.append({"verdict": "uncertain", "reasoning": "batch parse failure on citations agent response"})
    return verdicts[: len(claims)]
