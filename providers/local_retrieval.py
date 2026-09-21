"""Small, dependency-free local document retriever.

This is the first RAG layer: it indexes text-like files under ``knowledge/``
and ranks overlapping passages.  It is intentionally simple and auditable.
Semantic embeddings can be added behind the same interface after retrieval is
evaluated on real document questions.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import logging_utils

SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown", ".rst", ".csv", ".json"}


def retrieve(config, query: str, limit: int | None = None) -> list[dict]:
    if not config.local_docs_enabled:
        return []
    root = Path(config.knowledge_dir)
    if not root.exists():
        return []
    query_terms = _terms(query)
    if not query_terms:
        return []
    candidates = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for index, passage in enumerate(_passages(text)):
            words = _terms(passage)
            overlap = query_terms & words
            if not overlap:
                continue
            score = len(overlap) / math.sqrt(max(1, len(query_terms) * len(words)))
            candidates.append((score, path, index, passage))
    selected = sorted(candidates, key=lambda item: item[0], reverse=True)[:limit or config.local_result_limit]
    findings = [{
        "segment_text": passage,
        "confidence": None,
        "source_url": path.resolve().as_uri(),
        "source_title": f"{path.name} · passage {index + 1}",
        "evidence_kind": "local_document_passage",
        "grounded": True,
    } for _, path, index, passage in selected]
    if findings:
        logging_utils.log_call(
            "Local document retrieval", query,
            "\n".join(f"- {row['source_title']}: {row['segment_text']}" for row in findings),
            provider="retrieval:local", extra={"findings_count": len(findings)},
        )
    return findings


def _terms(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]{3,}", text.lower()) if word not in {
        "the", "and", "for", "with", "that", "this", "from", "into", "what", "when", "where",
    }}


def _passages(text: str, size: int = 1200, overlap: int = 180):
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    passages = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + size)
        if end < len(cleaned):
            boundary = cleaned.rfind(". ", start + size // 2, end)
            if boundary > start:
                end = boundary + 1
        passages.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return passages
