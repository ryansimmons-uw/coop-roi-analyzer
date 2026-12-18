import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "analytics.db"


def get_connection() -> sqlite3.Connection:
    """Open a connection to the local SQLite database file."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # Lets us read columns by name if needed
    return conn


def init_db() -> None:
    """Create tables on server startup if they don't exist yet."""
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                target_role TEXT NOT NULL,
                matched_count INTEGER NOT NULL,
                top_3_skills TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                run_id INTEGER,
                rating INTEGER,
                dismissed_skill_id TEXT,
                comment TEXT
            )
        """)
        conn.commit()


def log_run(target_role: str, matched_count: int, top_3_skill_ids: list[str]) -> int:
    """Record an anonymous analysis run and return its run_id."""
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO runs (created_at, target_role, matched_count, top_3_skills)
            VALUES (?, ?, ?, ?)
            """,
            (now, target_role, matched_count, json.dumps(top_3_skill_ids)),
        )
        conn.commit()
        return cursor.lastrowid


def save_feedback(
    run_id: int | None,
    rating: int | None = None,
    dismissed_skill_id: str | None = None,
    comment: str | None = None,
) -> None:
    """Save user thumbs-up/down feedback or dismissed skill events."""
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO feedback (created_at, run_id, rating, dismissed_skill_id, comment)
            VALUES (?, ?, ?, ?, ?)
            """,
            (now, run_id, rating, dismissed_skill_id, comment),
        )
        conn.commit()