# deep-research-agent

A multi-agent research pipeline that turns a topic into a cited, structured report —
built with [LangGraph](https://github.com/langchain-ai/langgraph), Claude, and Gemini's
Google Search grounding.

Give it a topic, answer a few clarifying questions, and it plans a research outline,
searches the web branch by branch, checks its own coverage against the plan, closes
gaps with a targeted follow-up pass, then writes a cited report with an honest
"what we're not confident about" section.

## How it works

![Deep Research Agent architecture — Plan, Research, Review, and Write agents, with a shared Memory store feeding the critic persona and the judge](assets/architecture.png)

- **Plan** — a few clarifying questions about your goals, then a draft research outline.
  A second AI voice (a domain-expert persona, cached per subject) debates the plan
  before it's allowed to freeze.
- **Research** — searches the web per topic using Gemini's grounded search, files
  findings into a growing notes tree, stops each branch once it plateaus.
- **Review** — compares the finished tree against the original plan, flags gaps, and
  either an automated judge or you (`--manual-checkpoint`) decides which gaps are worth
  a targeted follow-up search.
- **Write & Finish** — writes the report section by section with numbered citations,
  spot-checks a sample of claims against their sources, and closes with an honest
  section on what's uncertain or was declined.

Every agent call is logged to `run_state/<run_id>/agent_log.jsonl` — the full
input/output trace of a run, not just its final output.

## Setup

Requires Python 3.11+.

```bash
git clone git@github.com:preet01/deep-research-agent.git
cd deep-research-agent
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your API keys to `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...
GEMINI_API_KEY=...
```

`GEMINI_API_KEY` is required either way — search always runs on Gemini's grounded
search tool, regardless of which provider does the reasoning. `ANTHROPIC_API_KEY` is
only needed if `REASONING_PROVIDER=claude` (the default). Flip it to `gemini` in `.env`
to run every reasoning-heavy agent on Gemini instead — no code change needed.

## Usage

```bash
python main.py --topic "What are good product management courses?" --profile test
```

`--profile test` uses small caps (3 topics, 1 search per topic, 2 search rounds) so a
first run is quick and cheap. Switch to `--profile full` once a test run looks right —
6 topics, 3 searches per topic, up to 6 search rounds.

The run will:
1. Ask a few clarifying questions in the terminal (capped at `--intake-turns`, default 3).
2. Run unattended through planning, search, and critique.
3. Pause once at the one human checkpoint — by default an automated judge resolves it;
   pass `--manual-checkpoint` to be asked yourself instead.
4. Finish unattended and write `run_state/<run_id>/final_report.html`.

Output lands in `run_state/<run_id>/`: the final report (`.md` and `.html`), the full
notes tree (`tree.json`), the agent call log (`agent_log.jsonl`), and a LangGraph
checkpoint database that lets a killed run resume from its last completed step.

`memory/` holds what persists across separate runs: cached reviewer personas per
subject domain, and a running log of past critique gaps and whether they were worth
chasing — so later runs on a similar topic get sharper over time.

## Architecture notes

- Every reasoning-heavy agent (plan drafting, plan critique, tree placement, coverage
  checking, fact checking, report writing) calls through one shared `call_llm()` —
  flip `REASONING_PROVIDER` and all of them move providers together. Only web search
  is pinned to Gemini, since its grounded search tool is what supplies verifiable
  source links.
- The human checkpoint is the pipeline's one real `interrupt()` — everything else's
  resumability comes from a SQLite-backed LangGraph checkpointer plus the files each
  step writes to `run_state/`.
- Search runs sequentially per topic in this version, not the parallel fan-out a
  production version would want — simpler to reason about while getting the graph
  right end to end.

## License

MIT — see [LICENSE](LICENSE).
