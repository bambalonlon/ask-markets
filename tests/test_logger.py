"""Tests for SK-06: Logger"""
import json
import sqlite3
import pytest
from skills.logger import init_db, log_action, log_query

@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    monkeypatch.setattr("skills.logger.DB_PATH", db)
    monkeypatch.setattr("skills.user_management.DB_PATH", db)
    import logging
    monkeypatch.setattr("skills.logger.LOG_FILE", tmp_path / "test.log")
    init_db()
    yield db

def _conn(db):
    c = sqlite3.connect(str(db))
    c.row_factory = sqlite3.Row
    return c

def test_log_action_writes_to_db(fresh_db):
    log_action(1, "test_action", "detail=xyz", "success")
    conn = _conn(fresh_db)
    rows = conn.execute("SELECT * FROM action_log").fetchall()
    assert len(rows) == 1
    assert rows[0]["action"] == "test_action"
    assert rows[0]["status"] == "success"

def test_log_query_writes_to_db(fresh_db):
    log_query(1, 1, "semiconductor stocks", "natural_language", 10, ["NVDA", "AVGO"], 123)
    conn = _conn(fresh_db)
    rows = conn.execute("SELECT * FROM query_log").fetchall()
    assert len(rows) == 1
    assert rows[0]["query_text"] == "semiconductor stocks"
    assert rows[0]["latency_ms"] == 123
    results = json.loads(rows[0]["results_json"])
    assert "NVDA" in results

def test_log_action_error_status(fresh_db):
    log_action(None, "fetch_data", "ticker=FAIL error=timeout", "error")
    conn = _conn(fresh_db)
    row = conn.execute("SELECT * FROM action_log WHERE status='error'").fetchone()
    assert row is not None
