"""LangGraph state object — see engineering-plan.md §2 for the design version this mirrors."""

from typing import Literal, TypedDict


class CritiqueItem(TypedDict):
    id: int
    area: str
    why: str
    missing: str
    critique_type: str  # e.g. "pricing", "stat-source", "coverage", "tree-error" — matches memory log buckets
    priority: str  # "elevated" | "standard" | "low" — memory-weighted label from the critique agent


class RunState(TypedDict, total=False):
    run_id: str
    profile: str
    topic: str
    user_goals: str
    research_contract: dict  # intent, report style, reader starting point, depth, and intake answers

    breakdown: str  # Agent A's structured decomposition of the ask
    plan_versions: list[dict]  # each: {"round": int, "tree_outline": list[str], "author": "A"|"B", "text": str}
    plan_final: dict  # {"tree_outline": list[str], ...}
    spec_round: int
    spec_last_changed: list[bool]  # rolling history of "did this round change anything"

    # Explicit "go find/look up X" requests Agent A noticed in the intake
    # conversation — noted here, not acted on yet. Executed once at the start
    # of the search loop (node_extraction in graph.py), not during intake,
    # per the user's request: note it now, act on it when search runs.
    extraction_requests: list[str]
    extraction_results: list[dict]  # each: {"request", "answer_text", "source_urls"} — filled in by node_extraction

    persona_domain: str
    agent_b_persona: str  # the actual persona text (cached or freshly written)
    persona_was_cached: bool

    tree: dict  # nested dict tree, see tree.py
    search_round: int
    search_branch_new_counts: dict[str, int]  # branch -> findings inserted this round
    total_search_calls: int

    critique_list: list[CritiqueItem]
    checkpoint_verdict: dict  # {"approved_ids": [...], "rejected_ids": [...], "notes": {id: str}, "feedback": str}

    report_draft: str
    citations_report: list[dict]
    currency_report: list[dict]
    final_report_md: str
    final_report_html_path: str

    run_dir: str  # run_state/<run_id>/
