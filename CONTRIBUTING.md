# Contributing

Thank you for improving the research agent.

1. Keep provider SDK imports inside `providers/`.
2. Preserve the HTML workflow and make new controls understandable.
3. Never commit API keys, `.env`, `settings.env`, `personal/`, user memory, run history, or private documents. Personal configuration belongs outside the repository.
4. Label evidence according to its actual origin. Search snippets and model syntheses are not original webpage quotations.
5. Treat invalid structured output as a visible error or bounded retry, never an empty successful result.
6. Add tests for provider contracts and workflow transitions you change.

Run `python -m unittest discover -v` before submitting. Include the provider combination used for manual testing and avoid claims about quality or speed without a reproducible comparison.
