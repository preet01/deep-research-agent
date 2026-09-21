#!/usr/bin/env python3
"""Local same-origin server for the Deep Research interface.

It keeps API keys on the machine, persists each research run, and connects the
browser to the existing LangGraph pipeline and its human checkpoint.
Run: python ui/server.py, then open http://localhost:8787.
"""
import json
import re
import shutil
import sys
import threading
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
# Running a file inside ui/ makes Python put ui/ (not the repository root) on
# sys.path. Add the root explicitly so `python ui/server.py` works as documented.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from agents import checkpoint_judge, spec_agent_a, report_editor
from config import load_config, provider_catalog, validate_provider_overrides
from graph import build_graph
from graph import node_currency_check, node_report_assembly, node_render
from consumer import CATEGORIES, context, validate_preferences
from agents import search
from tree import Tree, TreeNode, Finding
import logging_utils

UI_DIR = REPO_ROOT / "ui"
RUN_STATE_DIR = REPO_ROOT / "run_state"
PORT = 8787
# Each round re-runs the whole pipeline, so this multiplies cost linearly.
# Users choose their own round count per run (composer's "Revision rounds"
# select); DEFAULT covers requests that omit it, HARD_MAX is a sanity clamp
# so a stray/malicious value can't spin up an unbounded number of full passes.
DEFAULT_MAX_REVISION_ROUNDS = 1
HARD_MAX_REVISION_ROUNDS = 5
STAGE_COPY = {
    "intake": "Getting your research brief ready…", "plan": "Planning the research…",
    "research": "Researching your configured sources…", "review": "Reviewing coverage and gaps…",
    "checkpoint": "Your review is needed…", "followup": "Researching the approved gaps…",
    "currency": "Verifying recommendation availability…",
    "write": "Writing and checking the report…", "render": "Preparing the final report…",
    "editorial_review": "The configured editor is reviewing the finished report…",
    "complete": "Research complete.",
}


def now(): return datetime.now(timezone.utc).isoformat()

PREFERENCES_PATH = REPO_ROOT / "memory" / "consumer_preferences.json"
PREFERENCES_LOCK = threading.Lock()

def read_preferences():
    try:
        return validate_preferences(json.loads(PREFERENCES_PATH.read_text()))
    except (FileNotFoundError, ValueError):
        return {}

def save_preferences(value):
    value = validate_preferences(value)
    with PREFERENCES_LOCK:
        PREFERENCES_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = PREFERENCES_PATH.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2))
        temporary.replace(PREFERENCES_PATH)
    return value

def run_dir(run_id): return RUN_STATE_DIR / run_id
def status_path(run_id): return run_dir(run_id) / "ui_status.json"
def revision_dir(run_id, revision_round): return run_dir(run_id) / f"rev-{revision_round}"


def report_path(run_id):
    """Each revision round writes final_report.html into its own rev-N/
    subfolder (see invoke_graph); pre-revision-loop runs wrote it flat under
    run_dir. Check the status record's revisionDir first, then fall back to
    the flat legacy path, then to whatever revision folder is newest."""
    record = read_status(run_id) or {}
    directory = run_dir(run_id)
    revision_dir_name = record.get("revisionDir")
    if revision_dir_name:
        candidate = directory / revision_dir_name / "final_report.html"
        if candidate.exists():
            return candidate
    flat = directory / "final_report.html"
    if flat.exists():
        return flat
    revisions = sorted(directory.glob("rev-*/final_report.html"), key=lambda p: p.stat().st_mtime, reverse=True)
    return revisions[0] if revisions else None


def agent_log_paths(run_id):
    directory = run_dir(run_id)
    paths = list(directory.glob("rev-*/agent_log.jsonl"))
    flat = directory / "agent_log.jsonl"
    if flat.exists():
        paths.append(flat)
    return paths


def read_status(run_id):
    try: return json.loads(status_path(run_id).read_text())
    except (FileNotFoundError, json.JSONDecodeError): return None


def write_status(run_id, **changes):
    current = read_status(run_id) or {"runId": run_id, "createdAt": now()}
    current.update(changes); current["updatedAt"] = now()
    path = status_path(run_id); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp"); temporary.write_text(json.dumps(current, indent=2)); temporary.replace(path)
    return current


def public_status(record):
    allowed = {"runId", "topic", "profile", "state", "stage", "message", "intakeQuestions",
               "critiqueList", "reportUrl", "error", "details", "createdAt", "updatedAt", "completedAt", "researchContract", "lastStage",
               "revisionRound", "editorialReview", "reportHistory", "category", "preferences", "parentRunId", "feedback",
               "providerConfig"}
    payload = {key: value for key, value in record.items() if key in allowed}
    payload["maxRevisionRounds"] = record.get("maxRevisionRounds", DEFAULT_MAX_REVISION_ROUNDS)
    payload["metrics"] = run_metrics(record)
    return payload


def run_metrics(record):
    """Small, safe-to-poll summary of work done during this research run.
    Sums across every revision round's own agent_log.jsonl (plus the flat
    legacy path for runs predating the revision loop), so the totals shown
    reflect all rounds, not just whichever is currently running."""
    calls = gemini_calls = claude_calls = ollama_calls = search_calls = evidence_links = 0
    for log_path in agent_log_paths(record["runId"]):
        try:
            for line in log_path.read_text().splitlines():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue  # A worker may be in the middle of appending a line.
                provider = entry.get("provider", "")
                if provider in ("gemini", "claude", "ollama") or provider.startswith("editor:"):
                    calls += 1
                if provider == "gemini" or provider == "editor:gemini":
                    gemini_calls += 1
                elif provider == "claude" or provider == "editor:claude":
                    claude_calls += 1
                elif provider == "ollama" or provider == "editor:ollama":
                    ollama_calls += 1
                if provider.startswith("search:"):
                    search_calls += 1
                evidence_links += int(entry.get("findings_count", 0) or 0)
        except FileNotFoundError:
            pass

    elapsed_seconds = 0
    try:
        end_time = record.get("completedAt")
        if not end_time and record.get("state") in ("complete", "failed"):
            end_time = record.get("updatedAt")
        ended_at = datetime.fromisoformat(end_time) if end_time else datetime.now(timezone.utc)
        elapsed_seconds = max(0, int((ended_at - datetime.fromisoformat(record["createdAt"])).total_seconds()))
    except (KeyError, TypeError, ValueError):
        pass
    scope = record.get("details", {}).get("researchScope", {})
    return {
        "elapsedSeconds": elapsed_seconds,
        "modelCalls": calls,
        "geminiCalls": gemini_calls,
        "claudeCalls": claude_calls,
        "ollamaCalls": ollama_calls,
        "searchCalls": search_calls,
        "evidenceLinks": evidence_links,
        "plannedAreas": len(record.get("details", {}).get("plan", [])),
        "maxAreas": scope.get("maxAreas"),
        "maxResearchPasses": scope.get("maxResearchPasses"),
    }


def list_history():
    """Return completed reports, including runs created before the web UI existed."""
    entries = []
    for directory in RUN_STATE_DIR.iterdir() if RUN_STATE_DIR.exists() else []:
        if not directory.is_dir() or not re.fullmatch(r"[a-f0-9]{10}", directory.name):
            continue
        report = report_path(directory.name)
        if not report:
            continue
        record = read_status(directory.name) or {}
        topic = record.get("topic")
        if not topic:
            markdown_path = report.with_suffix(".md")
            if markdown_path.exists():
                title_match = re.search(r"^#\s+(.+?)\s*$", markdown_path.read_text(), flags=re.M)
                topic = title_match.group(1) if title_match else "Untitled research report"
            else:
                topic = "Untitled research report"
        entries.append({
            "runId": directory.name,
            "topic": topic,
            "state": record.get("state", "complete"),
            "updatedAt": record.get("updatedAt"),
            "createdAt": record.get("createdAt"),
            "reportUrl": f"/api/runs/{directory.name}/report",
            "sortTime": report.stat().st_mtime,
        })
    return sorted(entries, key=lambda item: item["sortTime"], reverse=True)


def update_stage(run_id, stage, details=None):
    changes = {"state": "running", "stage": stage, "message": STAGE_COPY[stage], "error": None}
    if details:
        merged_details = (read_status(run_id) or {}).get("details", {}).copy()
        merged_details.update(details)
        changes["details"] = merged_details
    write_status(run_id, **changes)


def invoke_graph(run_id, resume_verdict=None, revision_round=1):
    record = read_status(run_id)
    if not record: return
    try:
        config = load_config(record["profile"], record.get("providerConfig"))
        this_run_dir = revision_dir(run_id, revision_round)
        logging_utils.set_run_dir(str(this_run_dir))
        with SqliteSaver.from_conn_string(str(this_run_dir / "checkpoint.sqlite")) as checkpointer:
            graph = build_graph(config, checkpointer, progress_callback=lambda stage, details=None: update_stage(run_id, stage, details))
            # Each revision round is its own graph thread/checkpoint — a fresh
            # graph.invoke from draft_plan, not a resume of a prior round.
            graph_config = {"configurable": {"thread_id": f"{run_id}-rev{revision_round}"}}
            if resume_verdict is None:
                result = graph.invoke({"run_id": run_id, "profile": record["profile"], "topic": record["topic"],
                                       "user_goals": record["userGoals"], "research_contract": record.get("researchContract", {}),
                                       "run_dir": str(this_run_dir)}, config=graph_config)
            else:
                result = graph.invoke(Command(resume=resume_verdict), config=graph_config)
            if "__interrupt__" in result:
                payload = result["__interrupt__"][0].value
                if record.get("autoContinue"):
                    # The user explicitly chose not to pause for gap review. Keep the
                    # same checkpoint criteria, but let the existing judge apply them.
                    verdict = checkpoint_judge.auto_judge_checkpoint(
                        config, payload.get("critique_list", []),
                        result.get("plan_final", {}).get("tree_outline", []),
                    )
                    update_stage(run_id, "followup")
                    result = graph.invoke(Command(resume=verdict), config=graph_config)
                else:
                    write_status(run_id, state="awaiting_checkpoint", stage="checkpoint", message=STAGE_COPY["checkpoint"],
                                 critiqueList=payload.get("critique_list", []), revisionRound=revision_round,
                                 revisionDir=f"rev-{revision_round}")
                    return
        if not result.get("final_report_html_path"):
            raise RuntimeError("The pipeline finished without producing a report.")

        max_rounds = min(record.get("maxRevisionRounds", DEFAULT_MAX_REVISION_ROUNDS), HARD_MAX_REVISION_ROUNDS)
        history = (read_status(run_id) or {}).get("reportHistory", []) + [{
            "round": revision_round, "reportUrl": f"/api/runs/{run_id}/report/{revision_round}",
        }]
        write_status(run_id, revisionRound=revision_round, revisionDir=f"rev-{revision_round}",
                     reportUrl=f"/api/runs/{run_id}/report", reportHistory=history)

        if revision_round < max_rounds:
            write_status(run_id, state="running", stage="editorial_review", message=STAGE_COPY["editorial_review"])
            review = report_editor.review_report(
                config, record["topic"], record["userGoals"], result.get("research_contract", {}),
                result.get("plan_final", {}).get("tree_outline", []),
                result["final_report_md"], result.get("citations_report", []),
                result.get("currency_report", []),
            )
            feedback = report_editor.format_feedback_for_intake(review, revision_round)
            # Attach the review to the round it judged, not the round it triggers —
            # history[-1] is the entry just appended above for this revision_round.
            history[-1]["editorialReview"] = review
            write_status(run_id, editorialReview=review, reportHistory=history)
            if feedback:
                write_status(run_id, userGoals=record["userGoals"] + "\n\n" + feedback,
                             state="running", stage="plan", message=STAGE_COPY["plan"])
                invoke_graph(run_id, resume_verdict=None, revision_round=revision_round + 1)
                return
            # The configured editor found nothing worth another revision round.

        write_status(run_id, state="complete", stage="complete", message=STAGE_COPY["complete"], completedAt=now(), critiqueList=[],
                     reportUrl=f"/api/runs/{run_id}/report")
    except Exception as exc:
        # Keep the last completed/active stage so a failed run still explains
        # how far it got instead of erasing the roadmap.
        previous_status = read_status(run_id) or {}
        last_stage = previous_status.get("stage")
        exc_text = str(exc)
        # The generic "check the server window" message used to be the only
        # thing shown to the user even though nothing further is printed to
        # that window from this except block — the real cause (which, for a
        # depleted Gemini billing balance, already names the fix) was only
        # ever captured in internalError below, which the UI never displayed.
        # See KNOWN_ISSUES.md #7. Surface the specific case we've actually
        # hit; internalError still carries the raw exception for anything else.
        if "prepayment credits are depleted" in exc_text.lower():
            user_error = ("Gemini API credits are exhausted. Add billing at "
                          "https://ai.studio/projects, then retry.")
        else:
            user_error = ("The research run failed. Check the server window and this "
                          "run's agent log for details.")
        write_status(run_id, state="failed", stage=last_stage or "failed", lastStage=last_stage,
                     message="Research stopped before completion.",
                     error=user_error, internalError=exc_text)


def start_worker(run_id, verdict=None, revision_round=1):
    threading.Thread(target=invoke_graph, args=(run_id, verdict, revision_round), daemon=True).start()


def refine_worker(run_id, parent_id, instruction):
    """Preserve the original decision; reuse evidence and search only the change."""
    try:
        record = read_status(run_id)
        parent_report = report_path(parent_id)
        tree = Tree()
        tree.root = TreeNode.from_dict(json.loads((parent_report.parent / "tree.json").read_text()))
        directory = revision_dir(run_id, 1)
        directory.mkdir(parents=True, exist_ok=True)
        logging_utils.set_run_dir(str(directory))
        config = load_config(record["profile"], record.get("providerConfig"))
        _, findings = search.search_branch(config, record["topic"], "Updated requirements",
            instruction + "\nFind only evidence needed to resolve this changed preference; previous research is retained.",
            max_queries=2, constraints=record["userGoals"])
        for item in findings:
            tree.add_leaf(["Updated requirements"], Finding(
                text=item["segment_text"], segment_text=item["segment_text"], source_url=item["source_url"],
                source_title=item["source_title"], confidence=0.7, round=999,
                evidence_kind=item.get("evidence_kind", "legacy_generated_segment")))
        tree.save(str(directory / "tree.json"))
        state = {"topic": record["topic"], "run_dir": str(directory), "tree": tree.root.to_dict(),
                 "breakdown": record["userGoals"], "research_contract": record["researchContract"],
                 "checkpoint_verdict": {"rejected_ids": []}, "critique_list": []}
        if not findings:
            state["breakdown"] += "\nNo new sourced findings were returned. Clearly disclose limitations for the changed requirement."
        update_stage(run_id, "currency")
        state.update(node_currency_check(state, config))
        update_stage(run_id, "write")
        state.update(node_report_assembly(state, config))
        node_render(state)
        write_status(run_id, state="complete", stage="complete", completedAt=now(),
                     revisionDir="rev-1", revisionRound=1, reportUrl=f"/api/runs/{run_id}/report")
    except Exception as exc:
        write_status(run_id, state="failed", stage="failed", error="Could not finish this refinement. Your original result is saved.",
                     internalError=str(exc))


class Handler(BaseHTTPRequestHandler):
    def _json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(body)

    def _body(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length > 100_000: raise ValueError("request body is too large")
        value = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(value, dict): raise ValueError("expected an object")
        return value

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/preferences":
            self._json(HTTPStatus.OK, {"preferences": read_preferences()}); return
        if path == "/api/config":
            self._json(HTTPStatus.OK, provider_catalog()); return
        if path in ("/consumer.js", "/consumer.css", "/provider-options.css"):
            body = (UI_DIR / path[1:]).read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/javascript" if path.endswith(".js") else "text/css")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body); return
        if path in ("/", "/clean-read.html"):
            body = (UI_DIR / "clean-read.html").read_bytes()
            self.send_response(HTTPStatus.OK); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
        if path == "/api/runs":
            self._json(HTTPStatus.OK, {"runs": list_history()}); return
        match = re.fullmatch(r"/api/runs/([a-f0-9]{10})", path)
        if match:
            record = read_status(match.group(1)); self._json(HTTPStatus.OK if record else HTTPStatus.NOT_FOUND,
                public_status(record) if record else {"error": "run not found"}); return
        match = re.fullmatch(r"/api/runs/([a-f0-9]{10})/report", path)
        if match:
            report = report_path(match.group(1))
            if not report: self._json(HTTPStatus.NOT_FOUND, {"error": "report not ready"}); return
            body = report.read_bytes(); self.send_response(HTTPStatus.OK); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
        match = re.fullmatch(r"/api/runs/([a-f0-9]{10})/report/(\d+)", path)
        if match:
            report = revision_dir(match.group(1), int(match.group(2))) / "final_report.html"
            if not report.exists(): self._json(HTTPStatus.NOT_FOUND, {"error": "report not ready"}); return
            body = report.read_bytes(); self.send_response(HTTPStatus.OK); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
        self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        try: body = self._body()
        except (ValueError, json.JSONDecodeError) as exc: self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}); return
        if path == "/api/preferences":
            try:
                self._json(HTTPStatus.OK, {"preferences": save_preferences(body.get("preferences", {}))})
            except ValueError as exc:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        match = re.fullmatch(r"/api/runs/([a-f0-9]{10})/(refine|feedback)", path)
        if match:
            parent_id, action = match.groups()
            parent = read_status(parent_id)
            if not parent:
                self._json(HTTPStatus.NOT_FOUND, {"error": "Decision not found."}); return
            if action == "feedback":
                value = body.get("feedback", "")
                if not isinstance(value, str) or not value.strip() or len(value) > 2000:
                    self._json(HTTPStatus.BAD_REQUEST, {"error": "Add feedback under 2,000 characters."}); return
                write_status(parent_id, feedback=value.strip())
                self._json(HTTPStatus.OK, {"saved": True}); return
            instruction = body.get("instruction", "")
            if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 2000:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "Describe the change in under 2,000 characters."}); return
            report = report_path(parent_id)
            if parent.get("state") != "complete" or not report or not (report.parent / "tree.json").exists():
                self._json(HTTPStatus.CONFLICT, {"error": "Refinement needs a completed decision with saved evidence."}); return
            run_id = uuid.uuid4().hex[:10]
            write_status(run_id, topic=parent["topic"], profile=parent["profile"], category=parent.get("category", "general"),
                preferences=parent.get("preferences", {}), parentRunId=parent_id, maxRevisionRounds=1,
                providerConfig=parent.get("providerConfig", {}),
                researchContract=parent.get("researchContract", {}), state="running", stage="research", createdAt=now(),
                userGoals=parent.get("userGoals", "") + "\nLatest user refinement (overrides earlier preferences): " + instruction.strip(),
                critiqueList=[], error=None)
            threading.Thread(target=refine_worker, args=(run_id, parent_id, instruction.strip()), daemon=True).start()
            self._json(HTTPStatus.ACCEPTED, public_status(read_status(run_id))); return
        if path == "/api/runs":
            topic, profile = body.get("topic", ""), body.get("profile", "test")
            category = body.get("category", "general")
            if not isinstance(body.get("usePreferences", True), bool):
                self._json(HTTPStatus.BAD_REQUEST, {"error": "Preference setting must be true or false."}); return
            if not isinstance(category, str) or category not in CATEGORIES:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "Choose a valid experience."}); return
            max_revision_rounds = body.get("maxRevisionRounds", DEFAULT_MAX_REVISION_ROUNDS)
            if not isinstance(topic, str) or not topic.strip() or len(topic) > 4_000:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "topic must be a non-empty question"}); return
            if profile not in ("test", "full"):
                self._json(HTTPStatus.BAD_REQUEST, {"error": "profile must be test or full"}); return
            if not isinstance(max_revision_rounds, int) or not (1 <= max_revision_rounds <= HARD_MAX_REVISION_ROUNDS):
                self._json(HTTPStatus.BAD_REQUEST, {"error": f"maxRevisionRounds must be an integer from 1 to {HARD_MAX_REVISION_ROUNDS}"}); return
            try:
                providers = validate_provider_overrides(body.get("providers"))
                config = load_config(profile, providers)
                preferences = read_preferences() if body.get("usePreferences", True) else {}
                relevant = {k: v for k, v in preferences.items() if k in ("location", category)}
                decision_context = context(category, relevant)
                contract = spec_agent_a.draft_research_contract(config, topic.strip() + "\n" + decision_context, 3)
                contract["consumer_context"] = decision_context
                if category != "general":
                    contract["intent"], contract["report_style"] = "recommendation", "decision_guide"
            except Exception as exc: self._json(HTTPStatus.BAD_GATEWAY, {"error": f"Could not prepare intake: {exc}"}); return
            run_id = uuid.uuid4().hex[:10]
            effective_providers = (config.public_provider_config() if hasattr(config, "public_provider_config")
                                   else providers)
            write_status(run_id, topic=topic.strip(), profile=profile, maxRevisionRounds=max_revision_rounds, state="awaiting_intake", stage="intake",
                         category=category, preferences=relevant,
                         providerConfig=effective_providers,
                         message="A few quick questions will help focus the research.", intakeQuestions=contract["questions"], researchContract=contract, critiqueList=[], error=None,
                         details={"researchScope": {"maxAreas": config.max_branches, "maxResearchPasses": config.max_search_rounds},
                                  "providers": effective_providers})
            self._json(HTTPStatus.CREATED, public_status(read_status(run_id))); return
        match = re.fullmatch(r"/api/runs/([a-f0-9]{10})/intake", path)
        if match:
            run_id, record, answers = match.group(1), read_status(match.group(1)), body.get("answers", [])
            auto_continue = body.get("autoContinue", False)
            if not record or record.get("state") != "awaiting_intake": self._json(HTTPStatus.CONFLICT, {"error": "run is not awaiting intake"}); return
            if not isinstance(answers, list) or not all(isinstance(answer, str) for answer in answers): self._json(HTTPStatus.BAD_REQUEST, {"error": "answers must be an array of text"}); return
            if not isinstance(auto_continue, bool): self._json(HTTPStatus.BAD_REQUEST, {"error": "autoContinue must be true or false"}); return
            questions = record.get("intakeQuestions", [])
            if len(answers) != len(questions): self._json(HTTPStatus.BAD_REQUEST, {"error": "answer every intake question before continuing"}); return
            user_goals = "\n".join(
                f"Planner: {question.get('question', '') if isinstance(question, dict) else question}\nYou: {answer.strip()}"
                for question, answer in zip(questions, answers)
            ) or "No additional constraints supplied."
            contract = (record.get("researchContract") or {}).copy()
            contract["answers"] = {
                (question.get("field") if isinstance(question, dict) else f"answer_{index + 1}"): answer.strip()
                for index, (question, answer) in enumerate(zip(questions, answers))
            }
            user_goals = "Research contract:\n" + json.dumps(contract) + "\n\n" + user_goals
            write_status(run_id, userGoals=user_goals, researchContract=contract, autoContinue=auto_continue, state="running", stage="plan", message=STAGE_COPY["plan"]); start_worker(run_id)
            self._json(HTTPStatus.ACCEPTED, public_status(read_status(run_id))); return
        match = re.fullmatch(r"/api/runs/([a-f0-9]{10})/checkpoint", path)
        if match:
            run_id, record = match.group(1), read_status(match.group(1))
            if not record or record.get("state") != "awaiting_checkpoint": self._json(HTTPStatus.CONFLICT, {"error": "run is not awaiting a checkpoint decision"}); return
            approved, notes, feedback = body.get("approvedIds", []), body.get("notes", {}), body.get("feedback", "")
            item_ids = {item["id"] for item in record.get("critiqueList", [])}
            if not isinstance(approved, list) or not all(isinstance(i, int) and i in item_ids for i in approved) or not isinstance(notes, dict) or not isinstance(feedback, str) or len(feedback) > 4_000: self._json(HTTPStatus.BAD_REQUEST, {"error": "invalid checkpoint decision"}); return
            approved = list(dict.fromkeys(approved)); verdict = {"approved_ids": approved, "rejected_ids": sorted(item_ids - set(approved)), "notes": {str(k): str(v) for k, v in notes.items() if str(k).isdigit() and str(v).strip()}, "feedback": feedback.strip()}
            write_status(run_id, state="running", stage="followup", message=STAGE_COPY["followup"], critiqueList=[])
            start_worker(run_id, verdict, record.get("revisionRound", 1))
            self._json(HTTPStatus.ACCEPTED, public_status(read_status(run_id))); return
        self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_DELETE(self):
        path = urlparse(self.path).path
        match = re.fullmatch(r"/api/runs/([a-f0-9]{10})", path)
        if not match:
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"}); return
        run_id = match.group(1)
        directory = run_dir(run_id)
        if not directory.is_dir():
            self._json(HTTPStatus.NOT_FOUND, {"error": "run not found"}); return
        record = read_status(run_id) or {}
        if record.get("state") in ("running", "awaiting_checkpoint", "awaiting_intake"):
            self._json(HTTPStatus.CONFLICT, {"error": "This research is still running — wait for it to finish or fail before deleting."}); return
        shutil.rmtree(directory)
        self._json(HTTPStatus.OK, {"deleted": run_id})

    def log_message(self, format, *args): pass


if __name__ == "__main__":
    RUN_STATE_DIR.mkdir(exist_ok=True)
    print(f"Deep Research UI — http://localhost:{PORT}")
    ThreadingHTTPServer(("localhost", PORT), Handler).serve_forever()
