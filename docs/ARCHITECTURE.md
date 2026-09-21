# Architecture

## Design goals

- Independently replace model inference, internet discovery, and local retrieval.
- Reuse one model across several research roles.
- Preserve provenance and distinguish original passages from generated or search-result text.
- Follow unresolved evidence gaps rather than repeating broad searches.
- Keep the browser experience and local installation simple.

## Runtime flow

```text
User request
  → research contract and plan
  → branch research
      → local document retrieval (optional)
      → selected web discovery provider (optional)
      → deduplicate and store labelled findings
  → evidence-aware coverage review
  → approved unresolved gaps receive targeted searches
  → current-availability checks
  → section writing and citation-drift checks
  → configured editorial review (optional extra round)
  → deterministic HTML rendering
```

LangGraph controls the workflow. `providers/models.py` owns vendor model calls, `providers/discovery.py` owns web discovery, and `providers/local_retrieval.py` owns the initial local RAG implementation. `llm_clients.py` is a compatibility facade so existing agents do not import provider SDKs.

## Configuration lifecycle

Environment variables supply defaults and secrets. The HTML UI sends safe per-run overrides such as provider names, model ID, and local endpoint. The server validates these, saves the effective non-secret configuration with the run, and reuses it for resume/refinement. API keys never enter the browser or run-state record.

## Evidence types

- `local_document_passage`: text read from an indexed local file.
- `search_snippet`: text returned by Brave or SearXNG search results.
- `generated_grounded_span`: Gemini-generated text mapped to a source by grounding metadata.
- `generated_synthesis`: a model response with no usable source mapping.
- `legacy_generated_segment`: findings saved by older versions of the application.

These labels describe provenance, not truth probabilities. The existing `confidence` field is a prioritization heuristic assigned during tree placement.

## Extending storage and RAG

The initial local retriever uses auditable term overlap over bounded passages. Add embeddings only after measuring failures on representative document queries. A future embedding adapter should record model/version and index version and should not mix incompatible vectors. Hybrid retrieval can combine independently ranked lexical and semantic results.

## Known boundary

The application does not currently fetch, normalize, and archive every original web page. That is the next provenance milestone. A production implementation should add a fetch adapter, immutable passage records, claim-to-passage links, source dates, and deterministic citation validation.
