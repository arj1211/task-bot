import argparse
import sqlite3
import sys
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv

from agent_logic import process_user_message
from audit_logger import DB_PATH, new_turn_id

load_dotenv()


class ChatMessage(TypedDict):
    role: str
    content: str


FAILURE_MARKERS = [
    "Error: AI provider returned no choices",
    "Error: AI provider returned no choices after retries/fallbacks",
    "LLM Connection Error:",
    "LLM temporarily unavailable and fallback could not complete",
    "⚠️ Empty response",
    "```tool_code",
]

REGRESSION_DIALOGUE = [
    "Hello",
    "What boards do I have?",
    "Can you tell me what's on my wedding board?",
    "I just want to know what tasks are on the board",
    "What lists are in the wedding board?",
    "Can you add a task to my personal board",
]

SCENARIOS = {
    "board_introspection": [
        "Hello",
        "What boards do I have?",
        "Can you tell me what's on my wedding board?",
        "I just want to know what tasks are on the board",
        "What lists are in the wedding board?",
        "Show me tasks on that board again in short form",
        "Now show tasks on Projects board",
    ],
    "task_creation_flow": [
        "Can you add a task to my personal board",
        "Title called buy milk and eggs",
        "Can you add description called weekly grocery pickup",
        "Okay then add a comment to that card",
        "What do you need from me to add that comment?",
    ],
    "mixed_operations": [
        "What can you do?",
        "List my boards",
        "Show tasks on Projects board",
        "Move a card to Done",
        "Add a comment to a card",
        "I don't have card id right now, what should I do?",
        "What lists are in the Projects board?",
    ],
}

SCENARIO_MIN_TOOL_CALLS = {
    "board_introspection": 3,
    "task_creation_flow": 1,
    "mixed_operations": 3,
}


def _get_audit_event_count(session_id: str) -> int:
    if not Path(DB_PATH).exists():
        return 0

    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.execute(
            "SELECT COUNT(*) FROM audit_events WHERE session_id = ?", (session_id,)
        )
        row = cursor.fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()


def _get_audit_event_type_counts(session_id: str) -> dict[str, int]:
    if not Path(DB_PATH).exists():
        return {}

    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.execute(
            """
            SELECT event_type, COUNT(*)
            FROM audit_events
            WHERE session_id = ?
            GROUP BY event_type
            """,
            (session_id,),
        )
        return {event_type: count for event_type, count in cursor.fetchall()}
    finally:
        conn.close()


def run_turn(
    history: list[ChatMessage], user_text: str, *, session_id: str
) -> tuple[str, list[ChatMessage]]:
    turn_id = new_turn_id()
    history.append({"role": "user", "content": user_text})
    recent_history = history[-6:]
    response_text = process_user_message(
        recent_history,
        session_id=session_id,
        turn_id=turn_id,
    )
    if not response_text:
        response_text = "⚠️ Empty response from agent."
    history.append({"role": "assistant", "content": response_text})
    return response_text, history


def run_smoke_test() -> int:
    history: list[ChatMessage] = []
    session_id = "local_smoke"
    prompts = [
        "List my Trello boards.",
        "What can you help me do with Trello?",
    ]

    print("Running smoke test...\n")
    for idx, prompt in enumerate(prompts, start=1):
        print(f"[{idx}] user: {prompt}")
        try:
            response, history = run_turn(history, prompt, session_id=session_id)
        except Exception as exc:
            print(f"[{idx}] FAIL: unhandled exception: {exc}")
            return 1

        print(f"[{idx}] bot: {response}\n")

    print("Smoke test completed without unhandled exceptions.")
    return 0


def run_regression_test(repeats: int = 1) -> int:
    print("Running regression dialogue test...\n")
    all_ok = True

    for round_idx in range(1, repeats + 1):
        history: list[ChatMessage] = []
        session_id = f"local_regression_{round_idx}"
        print(f"=== Round {round_idx}/{repeats} ===")

        for step, prompt in enumerate(REGRESSION_DIALOGUE, start=1):
            print(f"[{step}] user: {prompt}")
            try:
                response, history = run_turn(history, prompt, session_id=session_id)
            except Exception as exc:
                print(f"[{step}] FAIL: unhandled exception: {exc}")
                return 1

            print(f"[{step}] bot: {response}\n")

            for marker in FAILURE_MARKERS:
                if marker in response:
                    print(f"[{step}] FAIL: matched failure marker: {marker}")
                    all_ok = False

    if not all_ok:
        print("Regression dialogue completed with failures.")
        return 1

    print("Regression dialogue completed without failure markers.")
    return 0


def run_scenarios(repeats: int = 1) -> int:
    print("Running extended scenario suite...\n")
    all_ok = True

    for round_idx in range(1, repeats + 1):
        for scenario_name, prompts in SCENARIOS.items():
            session_id = f"local_suite_{scenario_name}_{round_idx}"
            history: list[ChatMessage] = []
            print(f"=== Scenario: {scenario_name} (round {round_idx}/{repeats}) ===")
            start_events = _get_audit_event_count(session_id)

            for step, prompt in enumerate(prompts, start=1):
                print(f"[{step}] user: {prompt}")
                try:
                    response, history = run_turn(history, prompt, session_id=session_id)
                except Exception as exc:
                    print(f"[{step}] FAIL: unhandled exception: {exc}")
                    return 1

                print(f"[{step}] bot: {response}\n")
                for marker in FAILURE_MARKERS:
                    if marker in response:
                        print(f"[{step}] FAIL: matched failure marker: {marker}")
                        all_ok = False

            end_events = _get_audit_event_count(session_id)
            if end_events <= start_events:
                print("[audit] FAIL: no audit events were written for this scenario")
                all_ok = False
            else:
                event_counts = _get_audit_event_type_counts(session_id)
                print(f"[audit] event counts: {event_counts}")
                if event_counts.get("turn_end", 0) == 0:
                    print("[audit] FAIL: missing turn_end events")
                    all_ok = False
                if (
                    event_counts.get("llm_attempt", 0) == 0
                    and event_counts.get("intent_fallback_used", 0) == 0
                ):
                    print("[audit] FAIL: neither llm_attempt nor fallback events found")
                    all_ok = False

                min_tool_calls = SCENARIO_MIN_TOOL_CALLS.get(scenario_name, 0)
                if event_counts.get("tool_call_end", 0) < min_tool_calls:
                    print(
                        f"[audit] FAIL: expected at least {min_tool_calls} tool calls, got {event_counts.get('tool_call_end', 0)}"
                    )
                    all_ok = False

                if event_counts.get("llm_error", 0) > 0 and (
                    event_counts.get("llm_success", 0) == 0
                    and event_counts.get("intent_fallback_used", 0) == 0
                ):
                    print(
                        "[audit] FAIL: llm errors occurred but no recovery path (success or intent fallback)"
                    )
                    all_ok = False

    if not all_ok:
        print("Extended scenario suite completed with failures.")
        return 1

    print("Extended scenario suite completed without failures.")
    return 0


def run_repl() -> int:
    history: list[ChatMessage] = []
    session_id = "local_repl"
    print("Local test REPL. Type 'exit' to quit.")

    while True:
        try:
            user_text = input("you> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            return 0

        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            return 0

        try:
            response, history = run_turn(history, user_text, session_id=session_id)
        except Exception as exc:
            print(f"bot> ⚠️ Unhandled exception: {exc}")
            return 1

        print(f"bot> {response}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run local non-Telegram tests against agent logic."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a short non-interactive smoke test.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        help="Run a single prompt and exit.",
    )
    parser.add_argument(
        "--regression",
        action="store_true",
        help="Run the multi-turn regression dialogue test.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Repeat count for regression runs (default 1).",
    )
    parser.add_argument(
        "--suite",
        action="store_true",
        help="Run extended multi-scenario regression suite with audit checks.",
    )
    args = parser.parse_args()

    if args.smoke:
        return run_smoke_test()

    if args.regression:
        return run_regression_test(repeats=max(1, args.repeats))

    if args.suite:
        return run_scenarios(repeats=max(1, args.repeats))

    if args.prompt:
        history: list[ChatMessage] = []
        session_id = "local_prompt"
        try:
            response, _ = run_turn(history, args.prompt, session_id=session_id)
        except Exception as exc:
            print(f"FAIL: unhandled exception: {exc}")
            return 1
        print(response)
        return 0

    return run_repl()


if __name__ == "__main__":
    sys.exit(main())
