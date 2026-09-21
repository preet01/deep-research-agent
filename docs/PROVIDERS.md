# Provider guide

Provider code and personal credentials are separate. The application loads private
defaults from `~/.config/deep-research-agent/settings.env`; use `DRA_CONFIG_FILE` to
select another location. The repository's `.env.example` contains names and safe
example values only.

## Model providers

`REASONING_PROVIDER` and `EDITOR_PROVIDER` accept `ollama`, `claude`, or `gemini`. They may use the same provider. Ollama is called through its native local `/api/chat` endpoint.

Required credentials:

- Claude: `ANTHROPIC_API_KEY`
- Gemini: `GEMINI_API_KEY`
- Ollama: no API key; the configured service and model must be available

## Discovery providers

`SEARCH_PROVIDER` accepts:

- `gemini`: Google Search grounding; requires `GEMINI_API_KEY` and includes cloud model processing.
- `brave`: raw Brave results; requires `BRAVE_SEARCH_API_KEY`.
- `searxng`: JSON results from `SEARXNG_BASE_URL`.
- `none`: no web discovery.

Local document retrieval is independent and controlled by `LOCAL_DOCS_ENABLED` and `KNOWLEDGE_DIR`.

## Adding a model provider

1. Add an adapter in `providers/models.py` or a provider-specific module.
2. Return `ModelResult` with text, provider ID, and model ID.
3. Add the provider to configuration validation and HTML selection.
4. Validate required credentials only when the provider is selected.
5. Log provider/model metadata without secrets.
6. Add contract tests for success, timeout, authentication failure, empty output, and structured JSON behavior.

## Adding a discovery provider

1. Add an adapter in `providers/discovery.py`.
2. Return `(answer_text, findings)` using the documented finding fields.
3. Assign an accurate `evidence_kind`.
4. Keep credentials server-side.
5. Add configuration validation, UI metadata, and tests.

Do not put provider-specific conditions inside agent modules or graph nodes.
