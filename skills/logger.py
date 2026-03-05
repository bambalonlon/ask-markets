"""
SK-06: Logger / Audit Trail
Version: 0.2.0
Logs every action and query to SQLite and to a rotating log file.
"""
import sqlite3
import logging
import json
from datetime import datetime
from pathlib import Path
from config import DB_PATH

# Log file goes next to the DB — both in the local (non-synced) home dir
LOG_FILE = DB_PATH.parent / "ask_markets.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
_log = logging.getLogger("ask_markets")


def _get_conn():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create all tables if they don't exist."""
    conn = _get_conn()
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            name       TEXT NOT NULL,
            email      TEXT UNIQUE NOT NULL,
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS sessions (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER REFERENCES users(id),
            started_at TEXT DEFAULT (datetime('now')),
            ended_at   TEXT
        );
        CREATE TABLE IF NOT EXISTS query_log (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id      INTEGER REFERENCES users(id),
            session_id   INTEGER REFERENCES sessions(id),
            query_text   TEXT,
            query_type   TEXT,
            top_n        INTEGER,
            results_json TEXT,
            latency_ms   INTEGER,
            timestamp    TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS action_log (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id   INTEGER,
            action    TEXT,
            detail    TEXT,
            status    TEXT,
            timestamp TEXT DEFAULT (datetime('now'))
        );
    """)
    conn.commit()
    conn.close()
    _log.info("DB initialised at %s", DB_PATH)


def log_action(user_id: int | None, action: str, detail: str, status: str = "success"):
    conn = _get_conn()
    conn.execute(
        "INSERT INTO action_log (user_id, action, detail, status) VALUES (?,?,?,?)",
        (user_id, action, detail, status),
    )
    conn.commit()
    conn.close()
    _log.info("[action] user=%s action=%s status=%s detail=%s", user_id, action, status, detail)


def log_query(user_id: int | None, session_id: int | None, query_text: str,
              query_type: str, top_n: int, results: list, latency_ms: int):
    results_json = json.dumps(results)
    conn = _get_conn()
    conn.execute(
        """INSERT INTO query_log
           (user_id, session_id, query_text, query_type, top_n, results_json, latency_ms)
           VALUES (?,?,?,?,?,?,?)""",
        (user_id, session_id, query_text, query_type, top_n, results_json, latency_ms),
    )
    conn.commit()
    conn.close()
    _log.info("[query] user=%s q=%r type=%s top_n=%d latency=%dms", user_id, query_text, query_type, top_n, latency_ms)
