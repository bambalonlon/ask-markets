"""Tests for SK-03: Search & Retrieval (dense semantic pipeline)"""
import json
import numpy as np
import pytest
from unittest.mock import MagicMock

# ── Test corpus ───────────────────────────────────────────────────────────────

SAMPLE = [
    {"ticker": "NVDA", "name": "NVIDIA Corp",    "sector": "Technology",
     "industry": "Semiconductors", "market_cap": 2_000_000_000_000, "pe_ratio": 55.0,
     "description": "NVIDIA designs GPUs for gaming, AI workloads, and data center computing."},
    {"ticker": "JPM",  "name": "JPMorgan Chase", "sector": "Financial Services",
     "industry": "Banking",        "market_cap":   500_000_000_000, "pe_ratio": 12.0,
     "description": "JPMorgan is the largest US investment bank providing financial services."},
    {"ticker": "XOM",  "name": "ExxonMobil",     "sector": "Energy",
     "industry": "Oil & Gas",      "market_cap":   450_000_000_000, "pe_ratio": 14.0,
     "description": "ExxonMobil is a major integrated oil and gas exploration company."},
]

DIM = 4  # small dimension keeps tests fast


def _vec(direction: str) -> np.ndarray:
    """Return a unit vector in the requested semantic direction."""
    mapping = {
        "tech":    np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32),
        "finance": np.array([0.0, 0.9, 0.1, 0.0], dtype=np.float32),
        "energy":  np.array([0.0, 0.0, 0.9, 0.1], dtype=np.float32),
        "neutral": np.array([0.5, 0.5, 0.0, 0.0], dtype=np.float32),
    }
    v = mapping.get(direction, mapping["neutral"])
    return (v / np.linalg.norm(v)).astype(np.float32)


def _text_to_direction(text: str) -> str:
    t = text.lower()
    if any(w in t for w in ["gpu", "nvidia", "chip", "semiconductor", "ai", "data center", "gaming"]):
        return "tech"
    if any(w in t for w in ["bank", "finance", "investment", "jpmorgan", "financial"]):
        return "finance"
    if any(w in t for w in ["oil", "gas", "energy", "exxon", "exploration"]):
        return "energy"
    return "neutral"


def _mock_embed_model():
    model = MagicMock()
    def encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=32):
        # Mirror real sentence-transformers: single string → 1D array, list → 2D array
        if isinstance(texts, str):
            return _vec(_text_to_direction(texts))   # (D,)
        vecs = np.array([_vec(_text_to_direction(t)) for t in texts])  # (N, D)
        return vecs
    model.encode.side_effect = encode
    return model


def _mock_cross_encoder():
    ce = MagicMock()
    def predict(pairs, show_progress_bar=False):
        # Reward pairs where both query and passage share semantic direction
        scores = []
        for query, passage in pairs:
            qd = _text_to_direction(query)
            pd = _text_to_direction(passage)
            scores.append(3.0 if qd == pd else -1.0)
        return scores
    ce.predict.side_effect = predict
    return ce


@pytest.fixture(autouse=True)
def patch_all(tmp_path, monkeypatch):
    """Wire up dense index from mock embeddings and patch all file paths."""
    # Build deterministic embeddings for the 3 sample instruments
    emb_array = np.array([
        _vec("tech"),    # NVDA
        _vec("finance"), # JPM
        _vec("energy"),  # XOM
    ])
    # Sentence meta
    sentences_meta = {
        "NVDA": {
            "sentences": ["NVIDIA designs GPUs for gaming and AI.", "Data center computing is core to NVIDIA."],
            "embeddings": [_vec("tech").tolist(), _vec("tech").tolist()],
        },
        "JPM": {
            "sentences": ["JPMorgan is the largest US investment bank."],
            "embeddings": [_vec("finance").tolist()],
        },
        "XOM": {
            "sentences": ["ExxonMobil is a major oil and gas company."],
            "embeddings": [_vec("energy").tolist()],
        },
    }
    meta = {"tickers": ["NVDA", "JPM", "XOM"], "sentences": sentences_meta}

    emb_path    = tmp_path / "emb.npy"
    meta_path   = tmp_path / "meta.json"
    corpus_path = tmp_path / "corpus.json"

    np.save(str(emb_path), emb_array.astype(np.float32))
    meta_path.write_text(json.dumps(meta))
    corpus_path.write_text(json.dumps(SAMPLE))

    monkeypatch.setattr("skills.embedding_builder.DENSE_EMBEDDINGS_PATH", emb_path)
    monkeypatch.setattr("skills.embedding_builder.DENSE_META_PATH",       meta_path)
    monkeypatch.setattr("skills.embedding_builder.dense_index_ready",     lambda: True)
    monkeypatch.setattr("skills.embedding_builder._get_embed_model",      _mock_embed_model)
    monkeypatch.setattr("skills.data_ingestion.CORPUS_PATH",              corpus_path)
    monkeypatch.setattr("skills.logger.DB_PATH",  tmp_path / "test.db")
    monkeypatch.setattr("skills.logger.LOG_FILE", tmp_path / "test.log")

    # Patch cross-encoder inside search_retrieval
    monkeypatch.setattr("skills.search_retrieval._get_cross_encoder", _mock_cross_encoder)

    from skills.logger import init_db
    init_db()

    from skills.search_retrieval import invalidate_cache
    invalidate_cache()
    yield
    invalidate_cache()


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_is_ticker_query():
    from skills.search_retrieval import _is_ticker_query
    assert _is_ticker_query("AAPL")  is True
    assert _is_ticker_query("BRK-B") is True
    assert _is_ticker_query("semiconductor stocks") is False
    assert _is_ticker_query("TOOLONG") is False


def test_search_exact_ticker():
    from skills.search_retrieval import search
    result = search("NVDA", top_n=3)
    assert result["query_type"] == "ticker"
    assert result["results"][0]["ticker"] == "NVDA"
    assert result["results"][0]["final_score"] == 1.0


def test_search_exact_ticker_matching_terms_empty():
    from skills.search_retrieval import search
    result = search("NVDA", top_n=3)
    assert result["results"][0]["matching_terms"] == []


def test_search_nl_semiconductor_returns_nvda():
    from skills.search_retrieval import search
    result = search("GPU semiconductor AI chips", top_n=3)
    assert result["query_type"] == "natural_language"
    tickers = [r["ticker"] for r in result["results"]]
    assert "NVDA" in tickers, f"Expected NVDA in results, got {tickers}"


def test_search_nl_energy_returns_xom():
    from skills.search_retrieval import search
    result = search("oil gas energy exploration", top_n=3)
    assert result["query_type"] == "natural_language"
    tickers = [r["ticker"] for r in result["results"]]
    assert "XOM" in tickers, f"Expected XOM in results, got {tickers}"


def test_search_nl_finance_returns_jpm():
    from skills.search_retrieval import search
    result = search("investment bank financial services", top_n=3)
    assert result["query_type"] == "natural_language"
    tickers = [r["ticker"] for r in result["results"]]
    assert "JPM" in tickers, f"Expected JPM in results, got {tickers}"


def test_search_results_relevant_before_irrelevant():
    """Semantically relevant results (final_score > 0) must appear before gated ones."""
    from skills.search_retrieval import search
    result = search("GPU semiconductor AI chips", top_n=3)
    finals = [r.get("final_score", 0) for r in result["results"]]
    # Once we see a zero final_score, no positive score should follow it
    seen_zero = False
    for f in finals:
        if f == 0.0:
            seen_zero = True
        if seen_zero:
            assert f == 0.0, f"Positive final_score {f} appears after a gated result: {finals}"


def test_search_results_ordered_within_tier():
    """
    Relevant tier (final_score > 0) must be sorted by final_score descending.
    Gated tier (final_score == 0) must be sorted by market_cap descending.

    This ensures the most semantically relevant company ranks first even if it
    has a smaller market cap than other relevant results.  UBER should rank #1
    for "food delivery" despite having a smaller market cap than Google.
    """
    from skills.search_retrieval import search
    result = search("GPU semiconductor AI chips", top_n=3)
    results = result["results"]
    relevant = [r for r in results if r.get("final_score", 0) > 0]
    gated    = [r for r in results if r.get("final_score", 0) == 0]

    # Relevant tier: sorted by final_score descending
    finals = [r["final_score"] for r in relevant]
    assert finals == sorted(finals, reverse=True), (
        f"relevant tier not sorted by final_score desc: {finals}"
    )
    # Gated tier: sorted by market_cap descending (all have final_score=0)
    caps = [r.get("market_cap", 0) for r in gated]
    assert caps == sorted(caps, reverse=True), (
        f"gated tier not sorted by market_cap desc: {caps}"
    )


def test_search_returns_justification():
    from skills.search_retrieval import search
    result = search("investment bank finance", top_n=3)
    for r in result["results"]:
        assert "justification" in r
        assert isinstance(r["justification"], str)


def test_search_top_n_respected():
    from skills.search_retrieval import search
    result = search("technology stocks", top_n=2)
    assert result["count"] <= 2


def test_search_returns_matching_terms_list():
    from skills.search_retrieval import search
    result = search("GPU AI data center", top_n=3)
    for r in result["results"]:
        assert "matching_terms" in r
        assert isinstance(r["matching_terms"], list)


def test_semantic_matches_found_for_relevant_result():
    """NVDA has the highest final_score for a GPU query and must rank first."""
    from skills.search_retrieval import search
    result = search("GPU AI chips", top_n=3)
    # NVDA has the highest sim (tech direction) and a large market cap →
    # final_score is highest → sorts first in the relevant tier.
    assert result["results"][0]["ticker"] == "NVDA"
    # NVDA sentences are in tech direction → should match a tech query
    assert len(result["results"][0]["matching_terms"]) > 0


def test_relevance_gate_fires_for_irrelevant_results():
    """Companies with low cosine sim to query must have final_score == 0.0."""
    from skills.search_retrieval import search
    # Energy query: only XOM (energy direction) passes gate;
    # NVDA and JPM have cosine sim ≈ 0.0–0.11 (well below 0.35 gate)
    result = search("oil gas energy exploration", top_n=3)
    gated = [r for r in result["results"] if r["ticker"] in ("NVDA", "JPM")]
    for r in gated:
        assert r["final_score"] == 0.0, (
            f"{r['ticker']} has final_score={r['final_score']} but should be gated "
            f"(sim={r['sim_score']:.3f} < 0.35 for an energy query)"
        )
        assert "Semantically irrelevant" in r["justification"], (
            f"{r['ticker']} justification should say 'Semantically irrelevant': {r['justification']}"
        )


def test_query_expansion_known_key():
    """_expand_query should return the curated expansion for known short queries."""
    from skills.search_retrieval import _expand_query
    expanded = _expand_query("food delivery")
    assert "food delivery" in expanded.lower() or "delivery" in expanded.lower()
    assert len(expanded) > len("food delivery"), "Expansion should be longer than original"


def test_query_expansion_short_unknown_uses_template():
    """Short (≤3 token) queries not in the dict should get a template expansion."""
    from skills.search_retrieval import _expand_query
    expanded = _expand_query("rare metals")
    assert "rare metals" in expanded
    assert len(expanded) > len("rare metals"), "Template should add context words"


def test_query_expansion_long_query_unchanged():
    """Queries with >3 tokens should be returned unchanged."""
    from skills.search_retrieval import _expand_query
    q = "companies that manufacture electric vehicle batteries in Asia"
    assert _expand_query(q) == q


def test_dynamic_gate_higher_than_static_for_clustered_scores():
    """
    When all candidates have similar similarity scores (clustered), the dynamic
    gate should be raised above the static SIM_RELEVANCE_GATE floor.
    """
    # Import the config values we're testing against
    from config import SIM_RELEVANCE_GATE, TOP_K_GAP
    top_sim = 0.72
    effective_gate = max(SIM_RELEVANCE_GATE, top_sim - TOP_K_GAP)
    assert effective_gate > SIM_RELEVANCE_GATE, (
        f"Dynamic gate {effective_gate:.3f} should exceed static gate {SIM_RELEVANCE_GATE} "
        f"when top_sim={top_sim} and GAP={TOP_K_GAP}"
    )
    assert effective_gate == pytest.approx(top_sim - TOP_K_GAP, abs=1e-6)


def test_result_schema_complete():
    from skills.search_retrieval import search
    required_keys = {"ticker", "name", "sector", "market_cap", "pe_ratio",
                     "sim_score", "final_score", "justification", "matching_terms"}
    result = search("technology semiconductor", top_n=3)
    for r in result["results"]:
        assert required_keys.issubset(r.keys()), f"Missing keys in result: {required_keys - r.keys()}"
