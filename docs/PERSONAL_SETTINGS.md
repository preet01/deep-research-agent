# Personal settings

The repository is the reusable product. Your keys, provider preferences, private
documents, research history, and learned preferences are installation data and
should not be committed with it.

## Default locations

```text
~/.config/deep-research-agent/settings.env       API keys and provider defaults
~/.local/share/deep-research-agent/knowledge/    suggested private document folder
deep-research-agent/run_state/                   ignored local run output
deep-research-agent/memory/                      ignored local learned preferences
```

Create the private configuration:

```bash
mkdir -p ~/.config/deep-research-agent
cp .env.example ~/.config/deep-research-agent/settings.env
chmod 600 ~/.config/deep-research-agent/settings.env
```

Edit that file and add only the credentials you use. For a different location,
launch the application with `DRA_CONFIG_FILE=/private/path/settings.env`.

The application accepts a repository-local `.env` only as a backward-compatible
migration fallback. New installations should not create one.

## Example private defaults

```dotenv
REASONING_PROVIDER=gemini
EDITOR_PROVIDER=claude
SEARCH_PROVIDER=gemini

ANTHROPIC_API_KEY=your-private-key
GEMINI_API_KEY=your-private-key

KNOWLEDGE_DIR=/Users/your-name/.local/share/deep-research-agent/knowledge
LOCAL_DOCS_ENABLED=false
```

The browser may override provider choices for one run. It never receives or stores
the API keys.
