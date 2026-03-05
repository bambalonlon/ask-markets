"""Integration tests for SK-07: API Server"""
import json
import pickle
import pytest
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from fastapi.testclient import TestClient

SAMPLE = [
    {"ticker": "NVDA", "name": "NVIDIA Corp", "sector": "Technology", "industry": "Semiconductors",
     "market_cap": 2_000_000_000_000, "pe_ratio": 55.0,
     "description": "NVIDIA designs GPUs for gaming and AI data centers."},
    {"ticker": "JPM", "name": "JPMorgan Chase", "sector": "Financial Services", "industry": "Banking",
     "market_cap": 500_000_000_000, "pe_ratio": 12.0,
     "description": "JPMorgan is the largest US investment bank."},
]

@pytest.fixture
def client(tmp_path, monkeypatch):
    texts = [f"{i['name']} {i['sector']} {i['industry']} {i['description']}" for i in SAMPLE]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2), sublinear_tf=True)
    mat = vec.fit_transform(texts)

    vec_path = tmp_path / "vec.pkl"
    mat_path = tmp_path / "mat.pkl"
    corpus_path = tmp_path / "corpus.json"
    static_path = tmp_path / "static"
    db_path = tmp_path / "test.db"
    log_path = tmp_path / "test.log"
    
    static_path.mkdir(exist_ok=True)

    vec_path.write_bytes(pickle.dumps(vec))
    mat_path.write_bytes(pickle.dumps(mat))
    corpus_path.write_text(json.dumps(SAMPLE))

    # Patch before importing main
    monkeypatch.setattr("skills.embedding_builder.TFIDF_VECTORIZER_PATH", vec_path)
    monkeypatch.setattr("skills.embedding_builder.TFIDF_MATRIX_PATH", mat_path)
    monkeypatch.setattr("skills.data_ingestion.CORPUS_PATH", corpus_path)
    monkeypatch.setattr("skills.embedding_builder.index_ready", lambda: True)
    monkeypatch.setattr("skills.logger.DB_PATH", db_path)
    monkeypatch.setattr("skills.logger.LOG_FILE", log_path)
    monkeypatch.setattr("skills.user_management.DB_PATH", db_path)
    monkeypatch.setattr("config.BASE_DIR", tmp_path)

    from skills.search_retrieval import invalidate_cache
    invalidate_cache()

    from skills.logger import init_db
    init_db()

    from main import app
    client = TestClient(app)
    
    yield client
    
    invalidate_cache()

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"

def test_register_user(client):
    r = client.post("/user/register", json={"name": "Alice", "email": "alice@test.com"})
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["user"]["email"] == "alice@test.com"

def test_query_nl(client):
    r = client.post("/query", json={"query": "GPU semiconductor AI", "top_n": 2})
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert len(data["results"]) > 0
    assert "ticker" in data["results"][0]

def test_query_ticker(client):
    r = client.post("/query", json={"query": "NVDA", "top_n": 1})
    assert r.status_code == 200
    data = r.json()
    assert data["query_type"] == "ticker"
    assert data["results"][0]["ticker"] == "NVDA"

def test_query_empty_returns_400(client):
    r = client.post("/query", json={"query": "", "top_n": 5})
    assert r.status_code == 400

def test_list_users(client):
    client.post("/user/register", json={"name": "Bob", "email": "bob@test.com"})
    r = client.get("/users")
    assert r.status_code == 200
    assert len(r.json()["users"]) >= 1
