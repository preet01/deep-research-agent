# Roadmap

The modular provider layer and evidence-aware follow-up loop are implemented.
The next improvements should be driven by repeatable evaluation, not by adding
more agents or providers for their own sake.

## Next: source archive and claim ledger

- Fetch allowed public source pages with redirect, size, timeout, and private-network protections.
- Store immutable passages with source URL, retrieval time, content hash, and evidence type.
- Link every material report claim to one or more stored passages.
- Make the citation checker validate claim-to-passage support rather than only wording drift.

## Next: evaluation harness

- Keep a small set of representative research questions and expected source properties.
- Measure citation correctness, important-claim coverage, unsupported-claim rate, latency, and cost.
- Compare provider combinations using the same questions and configuration snapshot.
- Add failure-injection tests for timeouts, malformed model JSON, missing credentials, and unavailable local services.

## Later: richer local retrieval

- Add an optional embedding index behind the local-retrieval interface.
- Use hybrid lexical and semantic ranking, with reranking only when measurements justify the extra cost.
- Record embedding model and index versions so incompatible vectors are never mixed.

## Later: production hardening

- Add authenticated multi-user storage and per-user document isolation.
- Enforce budgets, rate limits, cancellation, and provider-specific concurrency controls.
- Add OpenTelemetry-compatible traces while keeping prompts, documents, and secrets private by default.
- Move long-running jobs to a durable worker queue when deployment grows beyond a single machine.
