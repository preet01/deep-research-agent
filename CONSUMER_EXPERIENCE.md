# Consumer decisions

The local UI now presents Buy something, Go somewhere, Eat somewhere and Explore.
Run the existing `python ui/server.py` command and visit http://localhost:8787.
Restart an already running process to load changes. Existing reports are unchanged.

## Behavior

- Category-specific policies guide intake and research. Current requests override saved defaults.
- Preferences can be edited, forgotten, or disabled for an individual request. They live in
  `memory/consumer_preferences.json` on this computer; relevant fields are sent to configured model providers.
- Automatic gap review is selected by default. Standard mode performs one research pass;
  an optional extra review remains available under Research options.
- Decision guides lead with a pick, up to two alternatives, trade-offs and assumptions.
  Supporting report sections are collapsed. Explore retains the existing learning/report modes.
- Availability without returned source evidence is uncertain. Discovered product successors
  are checked separately. Additional headline options are checked before the brief is finalized.
- Refinement creates a separate run, reuses the original evidence tree, searches the changed
  requirement, rechecks currency and rewrites the result. The original remains intact.
- Feedback is stored with the decision. It does not silently update preferences; users can
  explicitly edit those settings to apply a lesson to future requests.

## Limits

These are web-research recommendations, not live retailer, reservation or travel inventory
integrations. There is no automated booking or buying. Availability and generation checks
still rely on model interpretation of returned sources. The brief's facts are not exhaustively
verified by deterministic code. Full research duration is still governed by the existing pipeline.

## Checks

Run `python -m unittest test_consumer` from the repository using its virtual environment.
Tests use mocked model calls and do not start the server or spend API credits.
