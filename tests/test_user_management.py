"""Tests for SK-05: User Management"""
import pytest
import sqlite3
from skills.logger import init_db
from skills.user_management import register_user, switch_user, list_users, get_active_session

@pytest.fixture(autouse=True)
def fresh_db(tmp_path, monkeypatch):
    db = tmp_path / "test.db"
    monkeypatch.setattr("skills.logger.DB_PATH", db)
    monkeypatch.setattr("skills.user_management.DB_PATH", db)
    init_db()
    yield

def test_register_new_user():
    result = register_user("Alice", "alice@example.com")
    assert result["name"] == "Alice"
    assert result["email"] == "alice@example.com"
    assert result["user_id"] > 0
    assert result["session_id"] > 0

def test_register_duplicate_email_returns_same_user():
    r1 = register_user("Alice", "alice@example.com")
    r2 = register_user("Alice", "alice@example.com")
    assert r1["user_id"] == r2["user_id"]

def test_switch_user_known_email():
    register_user("Bob", "bob@example.com")
    result = switch_user("bob@example.com")
    assert result["email"] == "bob@example.com"
    assert result["session_id"] > 0

def test_switch_user_unknown_email_raises():
    with pytest.raises(ValueError):
        switch_user("nobody@example.com")

def test_list_users_returns_all():
    register_user("Alice", "alice@example.com")
    register_user("Bob", "bob@example.com")
    users = list_users()
    emails = [u["email"] for u in users]
    assert "alice@example.com" in emails
    assert "bob@example.com" in emails

def test_get_active_session():
    result = register_user("Carol", "carol@example.com")
    session_id = get_active_session(result["user_id"])
    assert session_id == result["session_id"]
