"""
Long-term memory — the only state that survives between separate runs.
See engineering-plan.md §3. Two files:
  memory/critique_log.json      one JSON object per line (JSONL), appended after every run
  memory/personas/<domain>.md   Agent B's persona, cached per topic domain
"""

import json
import os
from typing import Optional

MEMORY_DIR = os.path.join(os.path.dirname(__file__), "memory")
CRITIQUE_LOG_PATH = os.path.join(MEMORY_DIR, "critique_log.json")
PERSONAS_DIR = os.path.join(MEMORY_DIR, "personas")


def _ensure_dirs():
    os.makedirs(PERSONAS_DIR, exist_ok=True)


def load_critique_summary() -> str:
    """Grouped-by-type approval-rate summary, fed into the critique agent's prompt."""
    _ensure_dirs()
    if not os.path.exists(CRITIQUE_LOG_PATH):
        return "No prior reports yet — no history to weight against."

    by_type = {}
    with open(CRITIQUE_LOG_PATH) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            t = entry["critique_type"]
            by_type.setdefault(t, {"raised": 0, "approved": 0})
            by_type[t]["raised"] += 1
            if entry["verdict"] == "approved":
                by_type[t]["approved"] += 1

    if not by_type:
        return "No prior reports yet — no history to weight against."

    parts = []
    for t, counts in sorted(by_type.items()):
        parts.append(f"{t} — {counts['approved']} raised, {counts['approved']}/{counts['raised']} approved by the human")
    return "Summary of prior reports (memory/critique_log.json): " + "; ".join(parts) + "."


def append_critique_log(run_id: str, date: str, items: list[dict], verdicts: dict):
    """One line per critique item, verdict resolved from the checkpoint. Any
    free-text note the human left on that item (main.py's checkpoint prompt)
    is carried along too — future tuning wants the "why," not just the verdict."""
    _ensure_dirs()
    approved_ids = set(verdicts.get("approved_ids", []))
    notes = verdicts.get("notes", {})
    with open(CRITIQUE_LOG_PATH, "a") as fh:
        for item in items:
            verdict = "approved" if item["id"] in approved_ids else "rejected"
            fh.write(json.dumps({
                "run_id": run_id,
                "date": date,
                "critique_type": item["critique_type"],
                "description": item["area"],
                "verdict": verdict,
                "human_note": notes.get(item["id"]) or notes.get(str(item["id"])),
            }) + "\n")


def load_persona(domain: str) -> Optional[str]:
    _ensure_dirs()
    path = os.path.join(PERSONAS_DIR, f"{domain}.md")
    if os.path.exists(path):
        with open(path) as fh:
            return fh.read()
    return None


def save_persona(domain: str, persona_text: str):
    _ensure_dirs()
    path = os.path.join(PERSONAS_DIR, f"{domain}.md")
    with open(path, "w") as fh:
        fh.write(persona_text)
