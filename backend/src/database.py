import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DB_PATH = BASE_DIR / "data" / "analytics.db"
DATABASE_URL = os.getenv("DATABASE_URL")

# Check if we should use Cloud PostgreSQL (Supabase) or local SQLite fallback
USE_POSTGRES = bool(DATABASE_URL and DATABASE_URL.startswith("postgresql://"))

if USE_POSTGRES:
    import psycopg2
    from psycopg2.extras import RealDictCursor


def get_connection():
    """Return a database connection (Supabase PostgreSQL if available, otherwise SQLite)."""
    if USE_POSTGRES:
        return psycopg2.connect(DATABASE_URL, cursor_factory=RealDictCursor)
    else:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        return conn


def init_db() -> None:
    """Create tables if using SQLite locally. (Supabase tables were created via SQL Editor)."""
    if USE_POSTGRES:
        # Tables are already created in Supabase!
        return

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
        conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                run_id INTEGER,
                event_name TEXT NOT NULL,
                role_slug TEXT,
                skill_id TEXT,
                metadata TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS visitors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                visitor_id TEXT UNIQUE NOT NULL,
                first_seen_at TEXT NOT NULL
            )
        """)
        conn.commit()


def log_run(target_role: str, matched_count: int, top_3_skill_ids: list[str]) -> int:
    """Record an anonymous analysis run and return its run_id."""
    now = datetime.now(timezone.utc).isoformat()
    top_3_json = json.dumps(top_3_skill_ids)

    if USE_POSTGRES:
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO runs (created_at, target_role, matched_count, top_3_skills)
                    VALUES (%s, %s, %s, %s)
                    RETURNING id
                    """,
                    (now, target_role, matched_count, top_3_json),
                )
                run_id = cur.fetchone()["id"]
                conn.commit()
                return run_id
        finally:
            conn.close()
    else:
        with get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO runs (created_at, target_role, matched_count, top_3_skills)
                VALUES (?, ?, ?, ?)
                """,
                (now, target_role, matched_count, top_3_json),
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

    if USE_POSTGRES:
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO feedback (created_at, run_id, rating, dismissed_skill_id, comment)
                    VALUES (%s, %s, %s, %s, %s)
                    """,
                    (now, run_id, rating, dismissed_skill_id, comment),
                )
                conn.commit()
        finally:
            conn.close()
    else:
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO feedback (created_at, run_id, rating, dismissed_skill_id, comment)
                VALUES (?, ?, ?, ?, ?)
                """,
                (now, run_id, rating, dismissed_skill_id, comment),
            )
            conn.commit()


def log_event(
    event_name: str,
    run_id: int | None = None,
    role_slug: str | None = None,
    skill_id: str | None = None,
    metadata: dict | None = None,
) -> None:
    """Log lightweight single-session KPI events."""
    now = datetime.now(timezone.utc).isoformat()
    meta_json = json.dumps(metadata) if metadata is not None else None

    if USE_POSTGRES:
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO events (created_at, run_id, event_name, role_slug, skill_id, metadata)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (now, run_id, event_name, role_slug, skill_id, meta_json),
                )
                conn.commit()
        finally:
            conn.close()
    else:
        with get_connection() as conn:
            conn.execute(
                """
                INSERT INTO events (created_at, run_id, event_name, role_slug, skill_id, metadata)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now, run_id, event_name, role_slug, skill_id, meta_json),
            )
            conn.commit()


def register_visitor(visitor_id: str) -> None:
    """Register a unique visitor ID if not already recorded."""
    now = datetime.now(timezone.utc).isoformat()

    if USE_POSTGRES:
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO visitors (visitor_id, first_seen_at)
                    VALUES (%s, %s)
                    ON CONFLICT (visitor_id) DO NOTHING
                    """,
                    (visitor_id, now),
                )
                conn.commit()
        finally:
            conn.close()
    else:
        with get_connection() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO visitors (visitor_id, first_seen_at)
                VALUES (?, ?)
                """,
                (visitor_id, now),
            )
            conn.commit()


def get_user_count() -> int:
    """Return the total number of unique registered visitors."""
    if USE_POSTGRES:
        conn = get_connection()
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS count FROM visitors")
                return cur.fetchone()["count"]
        finally:
            conn.close()
    else:
        with get_connection() as conn:
            cursor = conn.execute("SELECT COUNT(*) AS count FROM visitors")
            return cursor.fetchone()["count"]