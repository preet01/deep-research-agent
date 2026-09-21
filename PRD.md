# PRD: Deep Research Agent

**Status:** As-built — documents the current shipped behavior of the pipeline, not a
proposal. See [KNOWN_ISSUES.md](KNOWN_ISSUES.md) for confirmed gaps against this spec.

## 1. Overview

Deep Research Agent turns a plain-language topic into a cited, structured research
report. Its primary interface is a local browser application; a CLI remains available.
A LangGraph workflow interviews the user briefly, drafts and reviews a research plan,
searches configured internet and/or local sources branch by branch, reviews its own
coverage against the collected evidence, closes approved gaps, and writes an HTML
report with numbered citations and an honest section on uncertainty.

## 2. Problem statement

A single LLM call asked to "research X and write a report" tends to: skip depth in
favor of breadth, invent citations or attach real citations to the wrong claim, miss
its own gaps because nothing ever checks its output against its own plan, and present
uncertain claims with the same confidence as well-sourced ones. This project's bet is
that splitting those jobs across agents with distinct responsibilities — plan, search,
critique, write, fact-check — each pointed at a narrow task, produces a materially more
trustworthy report than one pass of a general-purpose model.

## 3. Goals

- Produce a report that names *specific, actionable* things (courses, restaurants,
  tools — whatever the topic calls for), not vague category-level summaries.
- Every specific claim in the report is traceable to a real, numbered source.
- The pipeline catches its own coverage gaps against the plan it committed to, before
  publishing — not just whatever the first search pass happened to find.
- Report writing is honest about what's uncertain or was explicitly declined, rather
  than presenting everything with uniform confidence.
- A run is fully unattended after intake, with one optional human checkpoint.
- Reasoning, editorial, and discovery providers are independently swappable per run
  without code changes. One Ollama model can fill all model roles.

### Non-goals

- Real-time/streaming report generation — a run takes minutes, not seconds.
- Multi-topic or comparative reports in one run (one topic per run).
- Hosting as a public multi-user service with authentication and tenant isolation.
- Fetching and archiving the full original text of every web page. Search snippets
  and grounded model spans are labelled honestly instead of being presented as raw
  webpage quotations.

## 4. Users

Single-user local tool today, for anyone who wants a structured, sourced writeup before
making a decision. It is not built for multi-tenant or team use; there is no
authentication or tenant isolation beyond per-run directories.

## 5. How it works

One topic flows through ten stages. Every agent call — full input and output — is
logged to `run_state/<run_id>/agent_log.jsonl`.

| # | Stage | Purpose | Key files |
|---|-------|---------|-----------|
| 1 | Intake | Ask the user up to `--intake-turns` clarifying questions (one batched call) about audience/goal/constraints — never about the topic itself, which is fixed | `agents/spec_agent_a.py:draft_intake_questions`, `main.py:run_intake` |
| 2 | Plan draft + debate | Agent A writes a structured breakdown + 4-6 branch tree outline; a cached domain-expert persona (Agent B) critiques it; A revises; repeats up to `max_spec_rounds` or until a round changes nothing | `agents/spec_agent_a.py`, `agents/spec_agent_b.py`, `agents/persona.py`, `graph.py:node_spec_loop` |
| 3 | Search | Per branch, combine optional local-document retrieval with the selected discovery adapter (Gemini grounding, Brave, SearXNG, or none), stopping a branch once it plateaus; label provenance and place findings in the evidence tree | `agents/search.py`, `providers/discovery.py`, `providers/local_retrieval.py`, `graph.py:node_search_loop` |
| 4 | Critique | Compare the finished tree and its actual evidence against the original plan; flag only consequential unresolved gaps, weighted by historical approval rate from `memory/critique_log.json` | `agents/critique.py`, `memory.py:load_critique_summary` |
| 5 | Checkpoint | The pipeline's one real `interrupt()`. By default an LLM (Checkpoint Judge) approves/rejects each flagged gap on the user's behalf; `--manual-checkpoint` asks the user directly in the terminal instead | `agents/checkpoint_judge.py`, `main.py:collect_checkpoint_verdict`, `graph.py:node_human_checkpoint` |
| 6 | Targeted search | One follow-up search per approved gap, findings placed into the tree the same way as stage 3 | `graph.py:node_targeted_search` |
| 7 | Currency check | For action-oriented recommendations, search for current availability and negative signals; fail closed to `uncertain` when no supporting source URL is returned | `agents/currency.py`, `graph.py:node_currency_check` |
| 8 | Write | One section per top-level branch, walking the whole subtree (not just direct leaves), citing only from a closed numbered source list built in code; a drift-check samples written claims against stored evidence; a closing "Confidence & gaps" section explains citation and availability uncertainty | `agents/report_assembly.py`, `agents/citations.py`, `graph.py:node_report_assembly` |
| 9 | Render + memory write | Render `.md` and `.html`; append critique verdicts for future priority-weighting; cache a new domain persona when needed | `agents/render.py`, `graph.py:node_render`, `graph.py:node_memory_write`, `memory.py` |
| 10 | Optional editorial revision | When more than one revision round was requested, the configured editor reviews the finished report; material issues become instructions for a bounded new research round | `agents/report_editor.py`, `ui/server.py:invoke_graph` |

Each search/targeted-search stage's tree-placement step also enforces scope
constraints (from the plan's breakdown) as a second check — findings that surfaced
despite being told to avoid a topic are dropped (`skip_excluded`), not inserted.

## 6. Functional requirements

1. Given `--topic` and a profile (`test`|`full`), the CLI must produce a run directory
   under `run_state/<run_id>/` containing `agent_log.jsonl`, `tree.json`,
   `checkpoint.sqlite`, `final_report.md`, and `final_report.html`.
2. Intake must ask no more than `--intake-turns` questions and must never ask about
   the topic itself, only about the user's goals/constraints within it.
3. The plan-debate loop must run at least one critique round and must terminate either
   at `max_spec_rounds` or when a round produces no change, whichever comes first.
4. Every named specific recommendation (course, place, tool, etc.) in the final report
   must carry at least one citation number resolving to a real URL in that section's
   source list.
5. The citations drift-check must run *after* section text is written, checking the
   actual written prose against the stored source segment — never the source segment
   against itself.
6. The checkpoint must produce the same verdict shape
   (`{approved_ids, rejected_ids, notes}`) whether resolved by a human
   (`--manual-checkpoint`) or the automated judge, so nothing downstream branches on
   which one ran.
7. A killed run must be resumable from its last completed LangGraph checkpoint via the
   SQLite-backed checkpointer in `checkpoint.sqlite`.
8. `REASONING_PROVIDER` (`claude`|`gemini`|`ollama`) controls reasoning-heavy agents;
   `EDITOR_PROVIDER` may override the final editor, and `SEARCH_PROVIDER`
   (`gemini`|`brave`|`searxng`|`none`) independently selects discovery. Credentials
   must be required only for providers selected by that run.
9. The final report must include a "Confidence & gaps" closing section summarizing
   what the citation check flagged and what the checkpoint declined to chase.
10. Critique verdicts from every completed run must be appended to
    `memory/critique_log.json` and must influence future runs' gap-priority weighting.

## 7. Non-functional requirements

- **Cost/speed tiers:** `test` profile (3 branches, 1 query/branch, 2 search rounds, 2
  citation samples) must complete for a few dollars and be usable to validate that
  every graph node fires correctly before running `full` (6 branches, 3 queries/branch,
  6 search rounds, 6 citation samples).
- **No silent data loss without a fallback:** parse failures on any LLM JSON response
  must degrade to a safe default (e.g. citations.py pads missing verdicts as
  `"uncertain"`, tree_insertion.py falls back to inserting everything under the
  current branch) rather than dropping the batch outright. (Note: this principle is
  explicitly *not* met everywhere yet — see [KNOWN_ISSUES.md #2](KNOWN_ISSUES.md#2-silent-drop-in-the-targeted-follow-up-path)
  and [#3](KNOWN_ISSUES.md#3-finding-extraction-can-discard-real-content).)
- **Traceability:** every agent call's full input/output must be recoverable from
  `agent_log.jsonl` after the fact, without needing to re-run anything.
- **Provider portability:** model and discovery choices require no code change and can
  be selected through private installation defaults or safe per-run browser settings.
  Secrets stay server-side and outside the source repository.

## 8. Success metrics

No analytics are collected. If this grows past a single-user tool, candidate metrics
include the percentage of named
recommendations with a resolvable citation, % of critique gaps approved by a human
vs. the auto-judge disagreeing with them, and report sections returning "no findings
captured" as a proxy for search-term failure.

## 9. Known limitations

Historical failures and their current status are tracked in
[KNOWN_ISSUES.md](KNOWN_ISSUES.md). The principal remaining evidence limitation is
that the system stores provider snippets or grounded spans rather than fetching and
archiving every original webpage. See [docs/ROADMAP.md](docs/ROADMAP.md).

## 10. Out of scope (current version)

- Parallel/fan-out search within a branch (search runs sequentially per topic — a
  deliberate simplification, per the README's architecture notes).
- Full-page fetch, immutable passage archive, and a claim-to-passage ledger.
- Public multi-user hosting without adding authentication, isolation, quotas, and a
  durable worker queue.
- Multi-user support, auth, or concurrent-run isolation beyond separate `run_id` dirs.

## Appendix: CLI & config reference

```
python main.py --topic "..." [--profile test|full] [--intake-turns N] [--manual-checkpoint]
```

| Profile | max_spec_rounds | max_search_rounds | max_branches | max_queries/branch | citation_sample_size |
|---|---|---|---|---|---|
| test | 2 | 2 | 3 | 1 | 2 |
| full | 4 | 6 | 6 | 3 | 6 |

`confidence_floor` is 0.75 in both profiles — the threshold `citations.py` weights
sampling toward.
