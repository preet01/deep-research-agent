# Modular Deep Research Agent

A local-first research application that plans a question, searches configured sources, follows important evidence gaps, and produces a cited HTML report. The browser interface is the primary way to use it.

The research workflow and service providers are separate. You can use one Ollama model for planning, research judgment, verification, writing, and editing; use Claude or Gemini for selected roles; choose Gemini grounding, Brave, SearXNG, or no internet discovery; and optionally search local documents.

> The application records the evidence returned by each discovery adapter. Gemini grounding returns generated, attributed spans; raw search adapters return snippets; local retrieval returns passages from your files. These are labelled separately and should not be mistaken for independently fetched quotations.

## Quick start

Requires Python 3.11+.

```bash
git clone https://github.com/preet01/deep-research-agent.git
cd deep-research-agent
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p ~/.config/deep-research-agent
cp .env.example ~/.config/deep-research-agent/settings.env
chmod 600 ~/.config/deep-research-agent/settings.env
python ui/server.py
```

Open [http://localhost:8787](http://localhost:8787). Research depth, model providers, internet discovery, and local documents are selectable under **Research options**.

### Local Ollama setup

Install Ollama and pull a model that fits your machine:

```bash
ollama pull qwen3:14b
```

Configure your private `~/.config/deep-research-agent/settings.env`:

```dotenv
REASONING_PROVIDER=ollama
EDITOR_PROVIDER=ollama
OLLAMA_MODEL=qwen3:14b
SEARCH_PROVIDER=none
LOCAL_DOCS_ENABLED=true
```

Add `.txt`, `.md`, `.rst`, `.csv`, or `.json` files to `knowledge/`. This mode can operate without cloud model APIs. With internet discovery set to `none`, it researches those documents plus the model's internal knowledge.

### Local reasoning with internet research

Choose one discovery provider:

```dotenv
# Google model + Google Search grounding
SEARCH_PROVIDER=gemini
GEMINI_API_KEY=...

# or raw Brave search results
SEARCH_PROVIDER=brave
BRAVE_SEARCH_API_KEY=...

# or a SearXNG instance you run
SEARCH_PROVIDER=searxng
SEARXNG_BASE_URL=http://127.0.0.1:8080
```

Gemini grounded discovery includes cloud model processing. Brave and SearXNG return search results which the selected reasoning model processes. A local SearXNG server still contacts its configured external search engines.

## How the system fits together

```text
Browser UI / CLI
       │
       ▼
Python application + LangGraph workflow
       ├── Model adapter ───── Ollama / Claude / Gemini
       ├── Discovery adapter ─ Gemini / Brave / SearXNG / none
       ├── Local retriever ─── knowledge/ files
       ├── Evidence tree ───── saved provenance and research state
       └── Renderer ────────── Markdown + HTML report
```

One model can perform four logical roles. The role is defined by instructions and evidence supplied to each call; it does not require four loaded models.

1. **Planner** turns the request into research questions.
2. **Researcher** looks for evidence about one area and sees what is already known.
3. **Verifier/reviewer** compares coverage with collected evidence and creates focused gap requests.
4. **Writer/editor** drafts the report and reviews the result.

When the reviewer finds an important unresolved question, the follow-up search receives the missing fact, existing evidence, previous context, and user guidance. This is more targeted than restarting the same broad search.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module boundaries,
[docs/PROVIDERS.md](docs/PROVIDERS.md) for configuration and adding adapters,
and [docs/ROADMAP.md](docs/ROADMAP.md) for the remaining provenance and
production milestones.

## Current evidence model

Local passages are original text from files. Raw web-search results are snippets supplied by the search provider. Gemini grounded spans are generated text with source attribution. The current citation agent checks whether report wording drifted from these stored findings; it does not yet fetch and archive every original webpage. This limitation is visible through `evidence_kind`.

## CLI

The existing CLI remains available and uses your private provider defaults:

```bash
python main.py --topic "What are good product management courses?" --profile test
```

`test` uses smaller research limits. `full` searches more areas and performs more passes. Results are written under `run_state/<run_id>/` with report files, evidence tree, logs, and the LangGraph checkpoint database.

## Development

```bash
python -m unittest discover -v
```

The repository is a modular monolith: the UI, workflow, and adapters live in one Python project, while Ollama and external search/model APIs run as services. This keeps local installation simple while preserving clear interfaces.

The open-source repository and personal installation are deliberately separate:

```text
deep-research-agent/                         public, safe to publish
~/.config/deep-research-agent/settings.env  private keys and preferences
```

Set `DRA_CONFIG_FILE` if you prefer another private configuration location. A
repository-local `.env` is supported only as a migration fallback. See
[docs/PERSONAL_SETTINGS.md](docs/PERSONAL_SETTINGS.md) and
[CONTRIBUTING.md](CONTRIBUTING.md). Do not commit keys, user memory, run history,
or private document collections.

## Project status

This is an evolving research application. Provider behavior, web content, and local-model quality vary. Test a provider combination on representative questions before relying on it for important decisions.

## License

MIT — see [LICENSE](LICENSE).
