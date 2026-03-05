"""Tests for SK-01: Data Ingestion"""
import json
import pytest
from unittest.mock import patch, MagicMock
from skills.data_ingestion import fetch_instrument, load_corpus
from config import CORPUS_PATH

MOCK_INFO = {
    "shortName": "Apple Inc.",
    "sector": "Technology",
    "industry": "Consumer Electronics",
    "marketCap": 3_000_000_000_000,
    "trailingPE": 29.5,
    "longBusinessSummary": "Apple Inc. designs, manufactures, and markets smartphones.",
    "country": "US",
}

def test_fetch_instrument_returns_dict():
    with patch("yfinance.Ticker") as MockTicker:
        MockTicker.return_value.info = MOCK_INFO
        result = fetch_instrument("AAPL")
    assert result is not None
    assert result["ticker"] == "AAPL"
    assert result["sector"] == "Technology"
    assert result["market_cap"] == 3_000_000_000_000
    assert "description" in result
    assert len(result["description"]) > 0

def test_fetch_instrument_handles_missing_description():
    info = {**MOCK_INFO, "longBusinessSummary": None}
    with patch("yfinance.Ticker") as MockTicker:
        MockTicker.return_value.info = info
        result = fetch_instrument("AAPL")
    assert result["description"]  # fallback description should be non-empty

def test_fetch_instrument_handles_exception(tmp_path, monkeypatch):
    monkeypatch.setattr("skills.logger.DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr("skills.logger.LOG_FILE", tmp_path / "test.log")
    from skills.logger import init_db
    init_db()
    
    with patch("yfinance.Ticker") as MockTicker:
        MockTicker.side_effect = Exception("Network error")
        result = fetch_instrument("BADTICKER")
    assert result is None

def test_load_corpus_raises_if_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("skills.data_ingestion.CORPUS_PATH", tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError):
        load_corpus()

def test_load_corpus_returns_list(tmp_path, monkeypatch):
    data = [{"ticker": "AAPL", "name": "Apple"}]
    p = tmp_path / "corpus.json"
    p.write_text(json.dumps(data))
    monkeypatch.setattr("skills.data_ingestion.CORPUS_PATH", p)
    result = load_corpus()
    assert isinstance(result, list)
    assert result[0]["ticker"] == "AAPL"
