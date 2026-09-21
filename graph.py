"""
LangGraph wiring. Scoping note for this first buildable version (see README
"What's not built yet"): the spec loop and search loop are each a *single*
graph node that loops internally in plain Python, rather than one graph node
per round wired with conditional edges. The one thing that has to be a real
graph-level construct is the human checkpoint — that's the only interrupt()
call in the whole pipeline, exactly as specced. Everything else's resumability
comes from the sqlite checkpointer wrapping the graph as a whole plus the
run_state/ files each node writes, not from per-round graph nodes.
Parallelizing the search loop across branches (engineering-plan.md §5/§8) is a
later build-order step, not in this version.

Run config (API keys, caps, model names) is bound into each node via
functools.partial rather than stored in graph state — state should be the
run's data, not its runtime dependencies, and it keeps state cleanly
serializable for the checkpointer.
"""

import os
from datetime import date

from langgraph.graph import StateGraph, END
from langgraph.types import interrupt

from state import RunState
from tree import Tree, TreeNode, Finding
import memory
from agents import spec_agent_a, spec_agent_b, persona as persona_agent
from agents import search, tree_insertion, critique as critique_agent
from agents import citations, currency as currency_agent, report_assembly, render as render_agent


def node_draft_plan(state: RunState, config) -> dict:
    breakdown, tree_lines = spec_agent_a.draft_breakdown_and_plan(
        config, state["topic"], state["user_goals"], state.get("research_contract", {}),
    )
    print("\n--- Plan v1 (Spec Agent A) ---")
    print(breakdown)
    for line in tree_lines:
        print(f"  - {line}")
    print("If this doesn't look like it's actually about your topic, Ctrl+C now — "
          "everything downstream builds on this tree.")
    return {"breakdown": breakdown, "plan_versions": [{"round": 0, "tree_outline": tree_lines}]}


def node_resolve_persona(state: RunState, config) -> dict:
    domain, persona_text, was_cached = persona_agent.resolve_persona(config, state["topic"])
    print(f"\n--- Agent B persona: domain='{domain}' ({'cached' if was_cached else 'written fresh'}) ---")
    return {"persona_domain": domain, "agent_b_persona": persona_text, "persona_was_cached": was_cached}


def node_spec_loop(state: RunState, config) -> dict:
    tree_outline = state["plan_versions"][-1]["tree_outline"]
    last_changed = []
    round_num = 0

    for round_num in range(1, config.max_spec_rounds + 1):
        critique_text = spec_agent_b.critique_round(
            config, state["agent_b_persona"], state["topic"], state["breakdown"], tree_outline
        )
        changed, tree_outline = spec_agent_b.revise_round(
            config, state["topic"], tree_outline, critique_text, state.get("research_contract", {}),
        )
        last_changed.append(changed)

        if len(last_changed) >= 2 and not last_changed[-1] and not last_changed[-2]:
            break  # two consecutive no-change rounds

    # Cap branches on the plan itself, not just on what gets searched — capping
    # only at search time (the old bug) left branches in plan_final that the
    # search loop would never touch, but the critique agent compares the tree
    # against the *full* plan_final, so every dropped branch was guaranteed to
    # come back as a "coverage" gap regardless of whether it mattered. If a
    # branch gets cut here, that's a real scope decision — flagged to the user
    # via print, not silently swallowed.
    if len(tree_outline) > config.max_branches:
        cut = tree_outline[config.max_branches:]
        tree_outline = tree_outline[: config.max_branches]
        print(f"\n--- Plan trimmed to {config.max_branches} branches (MAX_BRANCHES) — cut: "
              f"{[l.split(':')[0].strip() for l in cut]} ---")

    print(f"\n--- Plan finalized after {round_num} spec round(s) ---")
    for line in tree_outline:
        print(f"  - {line}")

    return {"plan_final": {"tree_outline": tree_outline}, "spec_round": round_num, "spec_last_changed": last_changed}


def node_search_loop(state: RunState, config) -> dict:
    tree_outline = state["plan_final"]["tree_outline"]
    t = Tree()
    total_calls = 0
    round_num = 0

    # Per-branch plateau tracking — a branch that inserts nothing this round is
    # skipped in every later round, instead of the old behavior of re-searching
    # EVERY branch EVERY round regardless of whether it had already gone quiet.
    # This isn't a new risk: the surrounding loop already treats "nothing new
    # this round" as a valid signal to stop searching entirely (the global
    # early-stop below), so it's already-accepted logic to apply the same
    # signal per branch instead of only globally. Real savings — a branch that
    # plateaus in round 2 of a 6-round full run no longer burns 4 more calls
    # finding nothing, every time.
    active_branches = list(tree_outline)

    for round_num in range(1, config.max_search_rounds + 1):
        if not active_branches:
            round_num -= 1  # this round never ran — don't count it in search_round
            break

        any_new_this_round = False
        still_active = []
        print(f"\n--- Search round {round_num} ({len(active_branches)}/{len(tree_outline)} branches active) ---")
        for branch_line in active_branches:
            branch_name = branch_line.split(":", 1)[0].strip()
            branch_desc = branch_line.split(":", 1)[1].strip() if ":" in branch_line else ""

            _, findings = search.search_branch(
                config, state["topic"], branch_name, branch_desc, config.max_queries_per_branch,
                constraints=state.get("breakdown", ""),
                known_evidence=t.evidence_summary(max_chars=6000),
            )
            total_calls += 1

            decisions = tree_insertion.decide_placements(
                config, branch_name, t.outline(), findings, constraints=state.get("breakdown", "")
            )
            inserted = 0
            for d in decisions:
                if d["action"] in ("skip_duplicate", "skip_excluded"):
                    continue
                idx = d.get("finding_index")
                if idx is None or idx >= len(findings):
                    print(f"  [warning] {branch_name}: placement decision referenced "
                          f"finding_index={idx!r} but only {len(findings)} finding(s) exist "
                          f"— dropping decision: {d}")
                    continue
                f = findings[idx]
                t.add_leaf(d["path"], Finding(
                    text=f["segment_text"], source_url=f["source_url"], source_title=f["source_title"],
                    segment_text=f["segment_text"], confidence=d.get("confidence", 0.5), round=round_num,
                    evidence_kind=f.get("evidence_kind", "legacy_generated_segment"),
                ))
                any_new_this_round = True
                inserted += 1
            print(f"  {branch_name}: {len(findings)} findings, {inserted} inserted"
                  + ("" if inserted else " — plateaued, skipping in later rounds"))
            if inserted:
                still_active.append(branch_line)
            # Saved after every branch, not just once at the end of the whole
            # search loop — so a crash partway through (API error, quota
            # exhaustion, anything) leaves the tree with whatever was already
            # found instead of discarding it (see KNOWN_ISSUES.md #6).
            t.save(os.path.join(state["run_dir"], "tree.json"))

        active_branches = still_active
        if not any_new_this_round:
            print("  No new information this round — stopping early.")
            break

    print(f"\n--- Tree after search ({t.branch_count()} branches) ---\n{t.outline()}")
    t.save(os.path.join(state["run_dir"], "tree.json"))
    return {"tree": t.root.to_dict(), "search_round": round_num, "total_search_calls": total_calls}


def _tree_from_state(state: RunState) -> Tree:
    t = Tree()
    t.root = TreeNode.from_dict(state["tree"])
    return t


def node_critique(state: RunState, config) -> dict:
    t = _tree_from_state(state)
    items = critique_agent.run_critique(
        config, state["topic"], state["plan_final"]["tree_outline"],
        t.outline(), t.evidence_summary(),
    )
    return {"critique_list": items}


def node_human_checkpoint(state: RunState) -> dict:
    verdict = interrupt({
        "critique_list": state["critique_list"],
        "instructions": "Approve all, reject all, or approve/reject specific numbered items.",
    })
    return {"checkpoint_verdict": verdict}


def node_targeted_search(state: RunState, config) -> dict:
    t = _tree_from_state(state)

    approved_ids = set(state["checkpoint_verdict"].get("approved_ids", []))
    notes = state["checkpoint_verdict"].get("notes", {})
    overall_feedback = state["checkpoint_verdict"].get("feedback", "").strip()
    approved_items = [c for c in state["critique_list"] if c["id"] in approved_ids]
    print(f"\n--- Targeted follow-up search: {len(approved_items)} approved item(s) ---")

    for item in approved_items:
        note = notes.get(item["id"]) or notes.get(str(item["id"]))
        guidance = []
        if overall_feedback:
            guidance.append(f"Overall guidance from the human reviewer: {overall_feedback}")
        if note:
            guidance.append(f"Additional guidance for this area: {note}")
        instruction = item["missing"] + (f"\n\n{' '.join(guidance)}" if guidance else "")
        _, findings = search.search_branch(
            config, state["topic"], item["area"], instruction, max_queries=2,
            constraints=state.get("breakdown", ""),
            known_evidence=t.evidence_summary(max_chars=6000),
        )
        decisions = tree_insertion.decide_placements(
            config, item["area"], t.outline(), findings, constraints=state.get("breakdown", "")
        )
        for d in decisions:
            if d["action"] in ("skip_duplicate", "skip_excluded"):
                continue
            idx = d.get("finding_index")
            if idx is None or idx >= len(findings):
                print(f"  [warning] {item['area']}: placement decision referenced "
                      f"finding_index={idx!r} but only {len(findings)} finding(s) exist "
                      f"— dropping decision: {d}")
                continue
            f = findings[idx]
            t.add_leaf(d["path"], Finding(
                text=f["segment_text"], source_url=f["source_url"], source_title=f["source_title"],
                segment_text=f["segment_text"], confidence=d.get("confidence", 0.5), round=999,
                evidence_kind=f.get("evidence_kind", "legacy_generated_segment"),
            ))

        # Saved after every approved item, not just once at the end of the
        # loop — a crash on a later item (API error, quota exhaustion, a bad
        # LLM response) used to discard every earlier item's real, sourced
        # findings along with it (see KNOWN_ISSUES.md #6, caught concretely:
        # 17 and 9 real findings vanished this way on 2026-09-09).
        t.save(os.path.join(state["run_dir"], "tree.json"))

    return {"tree": t.root.to_dict()}


def node_report_assembly(state: RunState, config) -> dict:
    t = _tree_from_state(state)

    rejected_ids = set(state["checkpoint_verdict"].get("rejected_ids", []))
    rejected_items = [c for c in state["critique_list"] if c["id"] in rejected_ids]

    # Order matters here — write the sections FIRST, so the citations check runs
    # against what actually got written, not against a leaf's own segment_text
    # compared to itself (that was a real bug: a tautology that could never
    # catch drift, since drift is introduced by write_section's paraphrasing,
    # which hadn't happened yet when the check ran before this fix).
    print("\n--- Writing report sections ---")
    sections = report_assembly.write_all_sections(
        config, state["topic"], state.get("breakdown", ""), t,
        state.get("currency_report", []), state.get("research_contract", {}),
    )
    for name in sections:
        print(f"  wrote: {name}")

    all_leaves = t.all_leaves_with_path()
    sample = citations.sample_leaves(all_leaves, config.citation_sample_size, config.confidence_floor)
    # One batched call for the whole sample, not one call per claim — see
    # check_claims_batch's docstring. Each claim still gets its own section_text.
    claims_batch = [(sections.get(path[0] if path else None, ""), finding) for path, finding in sample]
    verdicts = citations.check_claims_batch(config, claims_batch)
    citations_report = [{"claim": finding.segment_text, **v} for (_, finding), v in zip(sample, verdicts)]

    print(f"\n--- Citations check: sampled {len(sample)} leaves (requested {config.citation_sample_size}) ---")
    for c in citations_report:
        print(f"  [{c['verdict']}] {c['claim'][:80]}")

    gaps_section = report_assembly.write_confidence_and_gaps(
        config, citations_report, rejected_items, state.get("currency_report", [])
    )
    contract = state.get("research_contract", {})
    shortlist = ""
    if contract.get("report_style") == "decision_guide":
        shortlist = report_assembly.write_recommendation_shortlist(
            config, state["topic"], state.get("breakdown", ""), t,
            state.get("currency_report", []),
        )
    final_md = report_assembly.assemble_final(
        state["topic"], sections, gaps_section, contract, shortlist,
    )
    return {"citations_report": citations_report, "final_report_md": final_md}


def node_currency_check(state: RunState, config) -> dict:
    """Check whether named, actionable recommendations are still current."""
    t = _tree_from_state(state)
    checks = currency_agent.run_currency_checks(config, t)
    inactive = [item["name"] for item in checks if item["status"] == "inactive"]
    uncertain = [item["name"] for item in checks if item["status"] == "uncertain"]
    print(f"\n--- Availability checks: {len(checks)} candidates; "
          f"{len(inactive)} inactive, {len(uncertain)} uncertain ---")
    if inactive:
        print(f"  Excluding inactive recommendations: {inactive}")
    return {"currency_report": checks}


def node_render(state: RunState) -> dict:
    out_path = os.path.join(state["run_dir"], "final_report.html")
    render_agent.render_html(state["final_report_md"], out_path)
    with open(os.path.join(state["run_dir"], "final_report.md"), "w") as fh:
        fh.write(state["final_report_md"])
    return {"final_report_html_path": out_path}


def node_memory_write(state: RunState) -> dict:
    memory.append_critique_log(
        state["run_id"], date.today().isoformat(), state["critique_list"], state["checkpoint_verdict"]
    )
    return {}


def build_graph(app_config, checkpointer, progress_callback=None):
    """Build the research graph.

    ``progress_callback`` is deliberately optional so the CLI stays unchanged.
    The local UI supplies one to expose truthful, node-level run status instead
    of animating a guessed progress sequence in the browser.
    """
    def _progress(stage, details=None):
        if progress_callback:
            progress_callback(stage, details)

    # Closures, not functools.partial — a partial's signature can confuse
    # LangGraph's own introspection of whether to inject its (unrelated)
    # RunnableConfig as a second argument. A closure always presents as a
    # plain single-argument (state) callable, which is unambiguous.
    def _wrap(fn, stage, details_fn=None):
        def _node(state):
            _progress(stage)
            result = fn(state, app_config)
            if details_fn:
                _progress(stage, details_fn(result))
            return result
        return _node

    def _checkpoint_node(state):
        _progress("checkpoint")
        return node_human_checkpoint(state)

    def _render_node(state):
        _progress("render")
        return node_render(state)

    def _memory_node(state):
        _progress("complete")
        return node_memory_write(state)

    g = StateGraph(RunState)
    g.add_node("draft_plan", _wrap(node_draft_plan, "plan"))
    g.add_node("resolve_persona", _wrap(node_resolve_persona, "plan"))
    g.add_node("spec_loop", _wrap(
        node_spec_loop, "plan",
        lambda result: {"plan": result.get("plan_final", {}).get("tree_outline", [])},
    ))
    g.add_node("search_loop", _wrap(
        node_search_loop, "research",
        lambda result: {"searchRounds": result.get("search_round", 0), "searchCalls": result.get("total_search_calls", 0)},
    ))
    g.add_node("critique", _wrap(
        node_critique, "review",
        lambda result: {"gapCount": len(result.get("critique_list", []))},
    ))
    g.add_node("human_checkpoint", _checkpoint_node)
    g.add_node("targeted_search", _wrap(node_targeted_search, "followup"))
    g.add_node("currency_check", _wrap(node_currency_check, "currency"))
    g.add_node("report_assembly", _wrap(node_report_assembly, "write"))
    g.add_node("render", _render_node)
    g.add_node("memory_write", _memory_node)

    g.set_entry_point("draft_plan")
    g.add_edge("draft_plan", "resolve_persona")
    g.add_edge("resolve_persona", "spec_loop")
    g.add_edge("spec_loop", "search_loop")
    g.add_edge("search_loop", "critique")
    g.add_edge("critique", "human_checkpoint")
    g.add_edge("human_checkpoint", "targeted_search")
    g.add_edge("targeted_search", "currency_check")
    g.add_edge("currency_check", "report_assembly")
    g.add_edge("report_assembly", "render")
    g.add_edge("render", "memory_write")
    g.add_edge("memory_write", END)

    return g.compile(checkpointer=checkpointer)
