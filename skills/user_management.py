"""
SK-05: User Management
Version: 0.2.0
Register users (name + email), switch active user, manage sessions.
"""
import sqlite3
from typing import Optional
from config import DB_PATH
from skills.logger import log_action, _log


def _get_conn():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def register_user(name: str, email: str) -> dict:
    """Register a new user or return existing. Opens a session."""
    conn = _get_conn()
    try:
        # Upsert user
        conn.execute(
            "INSERT OR IGNORE INTO users (name, email) VALUES (?,?)", (name, email)
        )
        conn.commit()
        row = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        user_id = row["id"]

        # Close any open sessions for this user
        conn.execute(
            "UPDATE sessions SET ended_at=datetime('now') WHERE user_id=? AND ended_at IS NULL",
            (user_id,),
        )
        # Open new session
        cur = conn.execute(
            "INSERT INTO sessions (user_id) VALUES (?)", (user_id,)
        )
        session_id = cur.lastrowid
        conn.commit()
        log_action(user_id, "register_or_login", f"email={email}", "success")
        _log.info("User registered/logged in: %s <%s> session=%d", name, email, session_id)
        return {"user_id": user_id, "name": row["name"], "email": row["email"], "session_id": session_id}
    finally:
        conn.close()


def switch_user(email: str) -> dict:
    """Switch to a different user by email (must already be registered)."""
    conn = _get_conn()
    try:
        row = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if not row:
            raise ValueError(f"No user found with email: {email}")
        user_id = row["id"]
        conn.execute(
            "UPDATE sessions SET ended_at=datetime('now') WHERE user_id=? AND ended_at IS NULL",
            (user_id,),
        )
        cur = conn.execute("INSERT INTO sessions (user_id) VALUES (?)", (user_id,))
        session_id = cur.lastrowid
        conn.commit()
        log_action(user_id, "switch_user", f"email={email}", "success")
        return {"user_id": user_id, "name": row["name"], "email": row["email"], "session_id": session_id}
    finally:
        conn.close()


def get_active_session(user_id: int) -> Optional[int]:
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT id FROM sessions WHERE user_id=? AND ended_at IS NULL ORDER BY started_at DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        return row["id"] if row else None
    finally:
        conn.close()


def get_user_history(user_id: int, limit: int = 50) -> list:
    conn = _get_conn()
    try:
        rows = conn.execute(
            """SELECT query_text, query_type, results_json, latency_ms, timestamp
               FROM query_log WHERE user_id=? ORDER BY timestamp DESC LIMIT ?""",
            (user_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def list_users() -> list:
    conn = _get_conn()
    try:
        rows = conn.execute("SELECT id, name, email, created_at FROM users ORDER BY created_at").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
