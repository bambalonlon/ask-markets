"""Tests for SK-02: Embedding Builder (dense semantic version)"""
import json
import numpy as np
import pytest
from unittest.mock import MagicMock, patch


# ── Shared fixtures ───────────────────────────────────────────────────────────

SAMPLE_INSTRUMENTS = [
    {"ticker": "AAPL", "name": "Apple Inc.", "sector": "Technology",
     "industry": "Consumer Electronics",
     "description": "Apple designs iPhones, Macs, and software services."},
    {"ticker": "JPM",  "name": "JPMorgan Chase", "sector": "Financial Services",
     "industry": "Banking",
     "description": "JPMorgan is a global investment bank providing financial services."},
    {"ticker": "XOM",  "name": "ExxonMobil", "sector": "Energy",
     "industry": "Oil & Gas",
     "description": "ExxonMobil explores, produces, and refines oil and natural gas."},
]

DIM = 4  # small dimension for tests


def _mock_model(dim=DIM):
    """Return a SentenceTransformer mock whose encode() returns deterministic vectors."""
    model = MagicMock()

    def encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32):
        if isinstance(texts, str):
            texts = [texts]
        vecs = []
        for t in texts:
            t_low = t.lower()
            if any(w in t_low for w in ["apple", "iphone", "technology", "software"]):
                v = np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32)
            elif any(w in t_low for w in ["bank", "financial", "investment", "jpmorgan"]):
                v = np.array([0.0, 0.9, 0.1, 0.0], dtype=np.float32)
            elif any(w in t_low for w in ["oil", "gas", "energy", "exxon"]):
                v = np.array([0.0, 0.0, 0.9, 0.1], dtype=np.float32)
            else:
                v = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
            if normalize_embeddings:
                norm = np.linalg.norm(v)
                v = v / norm if norm > 0 else v
            vecs.append(v)
        return np.array(vecs) if len(vecs) > 1 else vecs[0]

    model.encode.side_effect = encode
    return model


@pytest.fixture(autouse=True)
def patch_paths(tmp_path, monkeypatch):
    monkeypatch.setattr("skills.embedding_builder.DENSE_EMBEDDINGS_PATH", tmp_path / "emb.npy")
    monkeypatch.setattr("skills.embedding_builder.DENSE_META_PATH",       tmp_path / "meta.json")
    monkeypatch.setattr("skills.logger.DB_PATH",  tmp_path / "test.db")
    monkeypatch.setattr("skills.logger.LOG_FILE", tmp_path / "test.log")
    from skills.logger import init_db
    init_db()
    # Clear model cache so each test gets a fresh mock
    import skills.embedding_builder as eb
    eb._model_cache.clear()
    yield
    eb._model_cache.clear()


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_build_dense_index_creates_files(tmp_path, monkeypatch):
    monkeypatch.setattr("skills.embedding_builder._get_embed_model", lambda: _mock_model())

    from skills.embedding_builder import build_dense_index
    embeddings, meta = build_dense_index(SAMPLE_INSTRUMENTS)

    assert (tmp_path / "emb.npy").exists(), "dense_embeddings.npy should be created"
    assert (tmp_path / "meta.json").exists(), "dense_meta.json should be created"
    assert embeddings.shape[0] == len(SAMPLE_INSTRUMENTS)


def test_build_dense_index_correct_ticker_count(monkeypatch):
    monkeypatch.setattr("skills.embedding_builder._get_embed_model", lambda: _mock_model())

    from skills.embedding_builder import build_dense_index
    _, meta = build_dense_index(SAMPLE_INSTRUMENTS)

    assert meta["tickers"] == ["AAPL", "JPM", "XOM"]


def test_build_dense_index_sentence_meta_populated(monkeypatch):
    monkeypatch.setattr("skills.embedding_builder._get_embed_model", lambda: _mock_model())

    from skills.embedding_builder import build_dense_index
    _, meta = build_dense_index(SAMPLE_INSTRUMENTS)

    sentences = meta.get("sentences", {})
    # At least some tickers should have sentence-level data
    assert len(sentences) > 0
    for ticker, entry in sentences.items():
        assert "sentences" in entry
        assert "embeddings" in entry
        assert len(entry["sentences"]) == len(entry["embeddings"])


def test_load_dense_index_round_trips(tmp_path, monkeypatch):
    monkeypatch.setattr("skills.embedding_builder._get_embed_model", lambda: _mock_model())

    from skills.embedding_builder import build_dense_index, load_dense_index
    original_embeddings, original_meta = build_dense_index(SAMPLE_INSTRUMENTS)
    loaded_embeddings, loaded_meta = load_dense_index()

    np.testing.assert_array_almost_equal(original_embeddings, loaded_embeddings)
    assert original_meta["tickers"] == loaded_meta["tickers"]


def test_dense_index_ready_after_build(monkeypatch):
    monkeypatch.setattr("skills.embedding_builder._get_embed_model", lambda: _mock_model())

    from skills.embedding_builder import build_dense_index, dense_index_ready
    assert not dense_index_ready()
    build_dense_index(SAMPLE_INSTRUMENTS)
    assert dense_index_ready()


def test_index_ready_alias(monkeypatch):
    monkeypatch.setattr("skills.embedding_builder._get_embed_model", lambda: _mock_model())

    from skills.embedding_builder import build_dense_index, index_ready
    build_dense_index(SAMPLE_INSTRUMENTS)
    assert index_ready()


def test_encode_query_returns_normalised_vector(monkeypatch):
    monkeypatch.setattr("skills.embedding_builder._get_embed_model", lambda: _mock_model())

    from skills.embedding_builder import encode_query
    vec = encode_query("technology stocks")
    assert vec.ndim == 1
    norm = float(np.linalg.norm(vec))
    assert abs(norm - 1.0) < 1e-5, f"Expected unit vector, got norm={norm}"


def test_embeddings_are_float32(monkeypatch):
    monkeypatch.setattr("skills.embedding_builder._get_embed_model", lambda: _mock_model())

    from skills.embedding_builder import build_dense_index, load_dense_index
    build_dense_index(SAMPLE_INSTRUMENTS)
    embeddings, _ = load_dense_index()
    assert embeddings.dtype == np.float32
