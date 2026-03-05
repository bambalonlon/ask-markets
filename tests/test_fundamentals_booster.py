"""Tests for SK-04: Fundamentals Booster"""
import numpy as np
import pytest
from skills.fundamentals_booster import boost_scores, _detect_sector_from_query, _normalize_market_caps

INSTRUMENTS = [
    {"ticker": "AAPL", "name": "Apple", "sector": "Technology", "market_cap": 3_000_000_000_000, "pe_ratio": 29.5},
    {"ticker": "JPM",  "name": "JPMorgan", "sector": "Financial Services", "market_cap": 500_000_000_000, "pe_ratio": 12.0},
    {"ticker": "XOM",  "name": "ExxonMobil", "sector": "Energy", "market_cap": 450_000_000_000, "pe_ratio": 15.0},
]

def test_boost_scores_returns_sorted_list():
    scores = np.array([0.8, 0.5, 0.3])
    results = boost_scores(scores, INSTRUMENTS, "technology stocks")
    assert len(results) == 3
    assert results[0]["final_score"] >= results[1]["final_score"] >= results[2]["final_score"]

def test_boost_scores_has_required_keys():
    scores = np.array([0.5, 0.5, 0.5])
    results = boost_scores(scores, INSTRUMENTS, "test")
    for r in results:
        assert "ticker" in r
        assert "final_score" in r
        assert "justification" in r
        assert "sim_score" in r

def test_sector_detection():
    assert _detect_sector_from_query("semiconductor chip stocks") == "Technology"
    assert _detect_sector_from_query("oil gas exploration") == "Energy"
    assert _detect_sector_from_query("investment bank finance") == "Financial Services"
    assert _detect_sector_from_query("random words here") is None

def test_mktcap_normalization_max_is_one():
    norms = _normalize_market_caps(INSTRUMENTS)
    assert max(norms.values()) == pytest.approx(1.0, abs=0.01)
    assert all(0.0 <= v <= 1.0 for v in norms.values())

def test_sector_match_boosts_score():
    # sim scores must be >= SIM_RELEVANCE_GATE (0.35) or the gate zeroes them out.
    # Use 0.5 so both companies pass the gate; then sector match for AAPL
    # (Technology) should push its final_score above JPM's (Financial Services).
    scores = np.array([0.5, 0.5, 0.5])
    results = boost_scores(scores, INSTRUMENTS, "technology software")
    aapl = next(r for r in results if r["ticker"] == "AAPL")
    jpm  = next(r for r in results if r["ticker"] == "JPM")
    assert aapl["sector_match"] is True
    assert jpm["sector_match"] is False
    assert aapl["final_score"] > jpm["final_score"]
