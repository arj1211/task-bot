import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "logs"
DB_PATH = LOG_DIR / "audit_events.db"
JSONL_PATH = LOG_DIR / "audit_events.jsonl"

_lock = threading.Lock()
_initialized = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ensure_initialized() -> None:
    global _initialized
    if _initialized:
        return

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                session_id TEXT,
                turn_id TEXT,
                source TEXT,
                level TEXT NOT NULL,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_audit_session_turn
            ON audit_events(session_id, turn_id)
            """
        )
        conn.commit()
    finally:
        conn.close()

    _initialized = True


def new_turn_id() -> str:
    return str(uuid.uuid4())


def log_event(
    event_type: str,
    payload: dict[str, Any] | None = None,
    *,
    session_id: str | None = None,
    turn_id: str | None = None,
    source: str = "app",
    level: str = "INFO",
) -> None:
    record = {
        "timestamp": _utc_now(),
        "session_id": session_id,
        "turn_id": turn_id,
        "source": source,
        "level": level,
        "event_type": event_type,
        "payload": payload or {},
    }

    payload_json = json.dumps(record["payload"], ensure_ascii=False)

    with _lock:
        _ensure_initialized()

        conn = sqlite3.connect(DB_PATH)
        try:
            conn.execute(
                """
                INSERT INTO audit_events(timestamp, session_id, turn_id, source, level, event_type, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["timestamp"],
                    record["session_id"],
                    record["turn_id"],
                    record["source"],
                    record["level"],
                    record["event_type"],
                    payload_json,
                ),
            )
            conn.commit()
        finally:
            conn.close()

        with JSONL_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + os.linesep)


def get_paths() -> dict[str, str]:
    _ensure_initialized()
    return {
        "sqlite": str(DB_PATH),
        "jsonl": str(JSONL_PATH),
    }


def get_health_snapshot(error_limit: int = 10) -> dict[str, Any]:
    _ensure_initialized()

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        recent_errors = conn.execute(
            """
            SELECT timestamp, event_type, source, level, payload_json
            FROM audit_events
            WHERE level = 'ERROR'
            ORDER BY id DESC
            LIMIT ?
            """,
            (max(1, error_limit),),
        ).fetchall()

        recent_error_events = []
        for row in recent_errors:
            payload = json.loads(row["payload_json"])
            recent_error_events.append(
                {
                    "timestamp": row["timestamp"],
                    "event_type": row["event_type"],
                    "source": row["source"],
                    "level": row["level"],
                    "payload": payload,
                }
            )

        one_hour_ago = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        error_counts_last_hour_rows = conn.execute(
            """
            SELECT event_type, COUNT(*) as count
            FROM audit_events
            WHERE level = 'ERROR' AND timestamp >= ?
            GROUP BY event_type
            ORDER BY count DESC
            """,
            (one_hour_ago,),
        ).fetchall()
        error_counts_last_hour = {
            row["event_type"]: row["count"] for row in error_counts_last_hour_rows
        }

        provider_rows = conn.execute(
            """
            SELECT timestamp, event_type, payload_json
            FROM audit_events
            WHERE event_type IN ('llm_attempt', 'llm_success', 'llm_error')
            ORDER BY id DESC
            LIMIT 800
            """
        ).fetchall()

        provider_stats: dict[str, dict[str, Any]] = {}
        for row in provider_rows:
            payload = json.loads(row["payload_json"])
            provider = payload.get("provider")
            model = payload.get("model")
            if not provider:
                continue

            if provider not in provider_stats:
                provider_stats[provider] = {
                    "attempts": 0,
                    "successes": 0,
                    "errors": 0,
                    "last_model": model,
                    "last_success_at": None,
                    "last_error_at": None,
                    "last_error": None,
                }

            stats = provider_stats[provider]
            stats["last_model"] = model or stats["last_model"]

            if row["event_type"] == "llm_attempt":
                stats["attempts"] += 1
            elif row["event_type"] == "llm_success":
                stats["successes"] += 1
                if not stats["last_success_at"]:
                    stats["last_success_at"] = row["timestamp"]
            elif row["event_type"] == "llm_error":
                stats["errors"] += 1
                if not stats["last_error_at"]:
                    stats["last_error_at"] = row["timestamp"]
                    stats["last_error"] = str(payload.get("error", ""))[:240]

        total_events_row = conn.execute(
            "SELECT COUNT(*) as count FROM audit_events"
        ).fetchone()

        return {
            "total_events": total_events_row["count"] if total_events_row else 0,
            "error_event_count": len(recent_error_events),
            "recent_error_events": recent_error_events,
            "error_counts_last_hour": error_counts_last_hour,
            "provider_stats": provider_stats,
            "db_path": str(DB_PATH),
            "jsonl_path": str(JSONL_PATH),
        }
    finally:
        conn.close()
