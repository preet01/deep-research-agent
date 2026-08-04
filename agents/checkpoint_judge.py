"""Checkpoint Judge — stands in for the human at the one interrupt point in the
graph, by default (see main.py's --manual-checkpoint to ask a person instead).
Produces the exact verdict shape collect_checkpoint_verdict() does
({"approved_ids", "rejected_ids", "notes"}), so nothing downstream
(targeted_search, report_assembly, memory_write) has to change."""

import json

from llm_clients import call_llm

JUDGE_SYSTEM = """You are approving or rejecting research gaps on behalf of the
report's requester, who isn't available to answer. For each flagged gap, decide
whether it's worth spending one more search round on.

Approve only if the gap is: (1) genuinely missing from the tree, not already
covered under a different branch name, (2) squarely inside the plan's stated
scope and Definition of Done, not scope creep, and (3) specific enough that a
search could actually close it. Reject anything vague, redundant with existing
tree content, or outside what the plan actually asked for. The critique agent
already weighs historical approval value into each item's "priority" — when a
gap is genuinely borderline, let that priority tip the decision rather than
guessing.

For each approved item, you may add a one-sentence note sharpening what the
follow-up search should look for — the kind of steer a thoughtful reviewer
would add, not a restatement of "missing". Skip the note if nothing needs
sharpening.

Respond as JSON:
{"approved_ids": [1, 3], "notes": {"1": "one sentence, optional"},
 "reasoning": {"1": "one sentence why", "2": "one sentence why not"}}"""


def auto_judge_checkpoint(config, critique_list: list[dict], plan_outline: list[str]) -> dict:
    if not critique_list:
        return {"approved_ids": [], "rejected_ids": [], "notes": {}}

    all_ids = [item["id"] for item in critique_list]
    plan_text = "\n".join(f"- {l}" for l in plan_outline)
    items_text = "\n".join(
        f"{item['id']}. [{item.get('priority', '?')}] {item['area']}\n"
        f"   Why flagged: {item['why']}\n"
        f"   What's missing: {item.get('missing', '(not specified)')}"
        for item in critique_list
    )
    user_message = f"Plan:\n{plan_text}\n\nFlagged gaps:\n{items_text}"
    reply = call_llm(config, JUDGE_SYSTEM, user_message, extended_thinking=True, max_tokens=1536)

    try:
        start = reply.index("{")
        end = reply.rindex("}") + 1
        parsed = json.loads(reply[start:end])
    except (ValueError, json.JSONDecodeError):
        # Fall back to the critique agent's own priority signal rather than
        # blocking the pipeline on a parse failure.
        parsed = {"approved_ids": [i["id"] for i in critique_list if i.get("priority") == "elevated"]}

    approved = [i for i in parsed.get("approved_ids", []) if i in all_ids]
    rejected = [i for i in all_ids if i not in approved]
    notes = {int(k): v for k, v in parsed.get("notes", {}).items() if v}
    reasoning = parsed.get("reasoning", {})

    print("\n--- Checkpoint Judge (auto) ---")
    for item in critique_list:
        verdict = "approved" if item["id"] in approved else "rejected"
        why = reasoning.get(str(item["id"]), "")
        print(f"  {item['id']}. {item['area']}: {verdict}{' — ' + why if why else ''}")

    return {"approved_ids": approved, "rejected_ids": rejected, "notes": notes}
