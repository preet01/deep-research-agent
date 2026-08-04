"""
Structured logging of every reasoning/search call, for debugging and future
prompt tuning — what you asked for directly. Writes one JSON line per call to
run_state/<run_id>/agent_log.jsonl: stage (auto-detected from the calling
function), system prompt, user message, and the raw response.

Module-level "current run" rather than threading run_dir through every agent
function signature — safe because this app is single-threaded/sequential
(see graph.py's scoping note); would need revisiting if the search loop gets
parallelized later.
"""

import inspect
import json
import os
import time

_current_log_path = None


def set_run_dir(run_dir: str):
    global _current_log_path
    os.makedirs(run_dir, exist_ok=True)
    _current_log_path = os.path.join(run_dir, "agent_log.jsonl")


def _caller_stage() -> str:
    """Best-effort: module.function of whoever called into llm_clients, two frames up."""
    stack = inspect.stack()
    for frame in stack[2:6]:
        module = inspect.getmodule(frame.frame)
        name = module.__name__ if module else "?"
        if name not in ("llm_clients", "logging_utils"):
            return f"{name}.{frame.function}"
    return "unknown"


def log_call(system: str, user_message: str, response: str, provider: str, extra: dict = None):
    if not _current_log_path:
        return  # logging not initialized (e.g. a standalone unit test) — silently skip
    entry = {
        "ts": time.time(),
        "stage": _caller_stage(),
        "provider": provider,
        "system": system,
        "user_message": user_message,
        "response": response,
    }
    if extra:
        entry.update(extra)
    with open(_current_log_path, "a") as fh:
        fh.write(json.dumps(entry) + "\n")
