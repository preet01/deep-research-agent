"""
CLI entry point.

    python main.py --topic "What are good product management courses?" --profile test

The intake questions (Spec Agent A's questions for the user) happen here, before
the graph starts — one batched call drafts up to --intake-turns questions at
once, then the user answers each in turn. Not the pipeline's one interrupt.
The graph's only pause is the human checkpoint after the critique agent — by
default that pause is resolved automatically by the Checkpoint Judge (an LLM
call standing in for the human), not by asking. Pass --manual-checkpoint to be
asked instead.
"""

import argparse
import os
import uuid

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from config import load_config
from graph import build_graph
from agents import spec_agent_a, checkpoint_judge
import logging_utils

RUN_STATE_DIR = os.path.join(os.path.dirname(__file__), "run_state")


def run_intake(config, topic: str, max_turns: int) -> str:
    print(f"\nPlanner — intake for: {topic}\n")
    questions = spec_agent_a.draft_intake_questions(config, topic, max_turns)
    history = []
    for question in questions:
        print(f"Planner: {question}")
        answer = input("You: ")
        history.append({"role": "assistant", "content": question})
        history.append({"role": "user", "content": answer})
    return "\n".join(f"{h['role']}: {h['content']}" for h in history)


def collect_checkpoint_verdict(critique_list: list[dict]) -> dict:
    print("\n--- Human Checkpoint ---")
    if not critique_list:
        print("No gaps raised.")
        return {"approved_ids": [], "rejected_ids": [], "notes": {}}

    for item in critique_list:
        print(f"\n{item['id']}. [{item.get('priority', '?')}] {item['area']}")
        print(f"   Why flagged: {item['why']}")
        print(f"   What's missing: {item.get('missing', '(not specified)')}")

    raw = input(
        "\nApprove which item numbers? (comma-separated, 'all', or 'none'): "
    ).strip().lower()
    all_ids = [item["id"] for item in critique_list]
    if raw == "all":
        approved = all_ids
    elif raw == "none" or raw == "":
        approved = []
    else:
        approved = [int(x.strip()) for x in raw.split(",") if x.strip()]
    rejected = [i for i in all_ids if i not in approved]

    notes = {}
    print("\nWant to add feedback on any item? This gets passed to the follow-up "
          "search and logged for future tuning — not just a rating.")
    while True:
        which = input("Item number to add a note to (blank to finish): ").strip()
        if not which:
            break
        if not which.isdigit() or int(which) not in all_ids:
            print(f"  Not a valid item number: {which!r}")
            continue
        note_text = input(f"  Note for item {which}: ").strip()
        if note_text:
            notes[int(which)] = note_text

    return {"approved_ids": approved, "rejected_ids": rejected, "notes": notes}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", required=True)
    parser.add_argument("--profile", default="test", choices=["test", "full"])
    parser.add_argument("--intake-turns", type=int, default=3, help="cap on back-and-forth questions from Agent A")
    parser.add_argument("--manual-checkpoint", action="store_true",
                         help="ask a human at the checkpoint instead of the auto Checkpoint Judge")
    args = parser.parse_args()

    config = load_config(args.profile)
    print(f"Profile: {config.profile} | Reasoning provider: {config.reasoning_provider}")

    user_goals = run_intake(config, args.topic, args.intake_turns)

    run_id = uuid.uuid4().hex[:10]
    run_dir = os.path.join(RUN_STATE_DIR, run_id)
    os.makedirs(run_dir, exist_ok=True)
    logging_utils.set_run_dir(run_dir)
    print(f"Logging every agent call to: {os.path.join(run_dir, 'agent_log.jsonl')}")

    db_path = os.path.join(run_dir, "checkpoint.sqlite")
    with SqliteSaver.from_conn_string(db_path) as checkpointer:
        graph = build_graph(config, checkpointer)
        thread_config = {"configurable": {"thread_id": run_id}}

        initial_state = {
            "run_id": run_id,
            "profile": config.profile,
            "topic": args.topic,
            "user_goals": user_goals,
            "run_dir": run_dir,
        }

        result = graph.invoke(initial_state, config=thread_config)

        if "__interrupt__" in result:
            payload = result["__interrupt__"][0].value
            if args.manual_checkpoint:
                verdict = collect_checkpoint_verdict(payload["critique_list"])
            else:
                verdict = checkpoint_judge.auto_judge_checkpoint(
                    config, payload["critique_list"], result["plan_final"]["tree_outline"]
                )
            result = graph.invoke(Command(resume=verdict), config=thread_config)

    print(f"\nDone. Report: {result.get('final_report_html_path')}")
    print(f"Run state: {run_dir}")


if __name__ == "__main__":
    main()
