# Known limitations

This file intentionally contains no research logs, run identifiers, user prompts, or
personal data. Local diagnostic material belongs in the ignored `run_state/` folder.

## Original web pages are not archived

The discovery layer stores evidence returned by a provider:

- local document passages;
- Brave or SearXNG search snippets;
- Gemini-generated spans with grounding metadata; or
- generated synthesis when grounding metadata is unavailable.

These evidence types are labelled separately. The application does not yet fetch and
archive the complete original page or maintain a claim-to-passage ledger. Consequently,
the citation checker can detect wording drift against stored evidence but cannot prove
that every material claim is supported by immutable original text.

## Provider results vary

Search coverage, grounding metadata, structured-output reliability, latency, and model
quality vary by provider and model version. The workflow uses bounded retries and
fails closed for important availability checks, but a successful request is not proof
that the returned information is complete or current.

## Local retrieval is lexical

The built-in local retriever uses transparent term overlap over bounded passages. It
does not yet include embeddings, hybrid ranking, OCR, PDF extraction, or incremental
index versioning. See `docs/ROADMAP.md` for the proposed evaluation-first upgrade.

## Planning can overcomplicate vague requests

When a request contains few decision signals, a planning model may invent criteria
that are measurable but not useful. Intake questions and consumer-category policies
reduce this risk, but representative evaluation is still needed.

## Local single-user deployment only

The server has no authentication or tenant isolation. Bind it to localhost and do not
expose it publicly. Multi-user deployment requires authentication, per-user storage,
rate limits, and a durable job queue.

## Private local logs

Agent inputs and outputs can contain user prompts and retrieved content. They are
written under ignored local directories and must never be committed or attached to a
public issue without review and redaction.
