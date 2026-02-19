import argparse
import json
import sqlite3
from pathlib import Path

from audit_logger import DB_PATH


def print_summary(limit: int) -> int:
    if not Path(DB_PATH).exists():
        print(f"No audit database found at {DB_PATH}")
        return 1

    conn = sqlite3.connect(DB_PATH)
    try:
        print(f"Audit DB: {DB_PATH}")

        print("\nRecent sessions:")
        rows = conn.execute(
            """
            SELECT session_id, COUNT(*) as cnt, MAX(timestamp) as latest
            FROM audit_events
            GROUP BY session_id
            ORDER BY latest DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        for session_id, count, latest in rows:
            print(f"- {session_id} | events={count} | latest={latest}")

        print("\nTop error events:")
        rows = conn.execute(
            """
            SELECT event_type, COUNT(*)
            FROM audit_events
            WHERE level = 'ERROR'
            GROUP BY event_type
            ORDER BY COUNT(*) DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        if not rows:
            print("- none")
        for event_type, count in rows:
            print(f"- {event_type}: {count}")

    finally:
        conn.close()

    return 0


def print_session(session_id: str, limit: int) -> int:
    if not Path(DB_PATH).exists():
        print(f"No audit database found at {DB_PATH}")
        return 1

    conn = sqlite3.connect(DB_PATH)
    try:
        rows = conn.execute(
            """
            SELECT timestamp, level, event_type, payload_json
            FROM audit_events
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()

        if not rows:
            print(f"No events for session_id={session_id}")
            return 1

        for ts, level, event_type, payload_json in reversed(rows):
            payload = json.loads(payload_json)
            print(f"[{ts}] {level} {event_type} :: {payload}")

    finally:
        conn.close()

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect TaskBot audit trail")
    parser.add_argument("--session", type=str, help="Session ID to inspect")
    parser.add_argument("--limit", type=int, default=30, help="Rows to show")
    args = parser.parse_args()

    if args.session:
        return print_session(args.session, args.limit)
    return print_summary(args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
