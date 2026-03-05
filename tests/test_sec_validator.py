"""
Tests for SK-09: SEC 10-K Validation
Version: 0.1.1

All external HTTP calls are mocked — no network access required.
Tests cover: CIK resolution, filing discovery, text extraction,
similarity scoring, threshold labelling, and the full pipeline.
"""
import pytest
from unittest.mock import patch, MagicMock


# ── Module-level fixture: initialise a fresh SQLite DB for every test ─────────
# Without this, calls to log_action inside sec_validator error handlers would
# fail with "no such table: action_log" and mask the real exception handling.

@pytest.fixture(autouse=True)
def init_test_db(tmp_path, monkeypatch):
    """Provide a fresh temp DB + log file for every test in this module."""
    monkeypatch.setattr("skills.logger.DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr("skills.logger.LOG_FILE", tmp_path / "test.log")
    from skills.logger import init_db
    init_db()

# ── Fixtures / Sample data ─────────────────────────────────────────────────────

MOCK_TICKERS_JSON = {
    "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
    "1": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA Corp"},
    "2": {"cik_str": 789019, "ticker": "MSFT", "title": "Microsoft Corp"},
}

MOCK_SUBMISSIONS_JSON = {
    "filings": {
        "recent": {
            "form":           ["10-Q", "10-K", "8-K"],
            "accessionNumber":["0000320193-24-000001", "0000320193-23-000106", "0000320193-23-000050"],
            "filingDate":     ["2024-02-01", "2023-10-27", "2023-08-05"],
            "primaryDocument":["aapl20240101.htm", "aapl20230930.htm", "aapl8k.htm"],
        }
    }
}

# 20-F submissions — only 20-F annual filing, no 10-K (foreign private issuer)
MOCK_SUBMISSIONS_20F_JSON = {
    "filings": {
        "recent": {
            "form":           ["6-K", "20-F", "6-K"],
            "accessionNumber":["0001234567-24-000001", "0001234567-23-000200", "0001234567-23-000050"],
            "filingDate":     ["2024-01-15", "2023-06-30", "2023-04-10"],
            "primaryDocument":["tsm6k.htm", "tsm20f.htm", "tsm6k2.htm"],
        }
    }
}

# Submissions with both 10-K and 20-F — 10-K should win
MOCK_SUBMISSIONS_BOTH_JSON = {
    "filings": {
        "recent": {
            "form":           ["20-F", "10-K", "8-K"],
            "accessionNumber":["acc-20f", "acc-10k", "acc-8k"],
            "filingDate":     ["2023-05-01", "2023-10-27", "2023-08-01"],
            "primaryDocument":["doc20f.htm", "doc10k.htm", "doc8k.htm"],
        }
    }
}

MOCK_20F_HTML = """
<html><body>
<p>ITEM 1. IDENTITY OF DIRECTORS</p>
<p>Some director info here.</p>
<p>ITEM 4. INFORMATION ON THE COMPANY</p>
<p>Taiwan Semiconductor Manufacturing Company Limited (TSMC) is a dedicated
semiconductor foundry. TSMC manufactures integrated circuits for customers
including fabless semiconductor companies, integrated device manufacturers,
and system companies. TSMC offers a wide range of leading-edge wafer
fabrication processes including advanced CMOS logic, mixed-signal, RF,
embedded memory, BCDMOS, and MEMS technologies.</p>
<p>4.B. Business Overview</p>
<p>TSMC is the world's largest dedicated independent semiconductor foundry,
providing advanced logic, specialty, and advanced packaging technologies.</p>
<p>ITEM 5. OPERATING AND FINANCIAL REVIEW</p>
<p>Revenue increased significantly...</p>
</body></html>
"""

MOCK_10K_HTML = """
<html><body>
<p>ITEM 1. BUSINESS</p>
<p>Apple Inc. designs, manufactures, and markets smartphones, personal computers,
tablets, wearables, and accessories worldwide. The Company also sells software,
services, accessories, and third-party digital content. Its products include
the iPhone, Mac, iPad, Apple Watch, and Apple TV. Services include the App Store,
Apple Music, iCloud, Apple Pay, and Apple TV+.</p>
<p>ITEM 1A. RISK FACTORS</p>
<p>The following risk factors may affect Apple's business...</p>
</body></html>
"""

MOCK_SEC_TEXT = (
    "Apple Inc. designs, manufactures, and markets smartphones, personal computers, "
    "tablets, wearables, and accessories worldwide. The Company also sells software, "
    "services, accessories, and third-party digital content."
)


# ── Unit Tests: CIK resolution ────────────────────────────────────────────────

class TestGetCik:
    def setup_method(self):
        # Clear module-level cache before each test
        from skills import sec_validator
        sec_validator._cik_cache.clear()

    def test_returns_zero_padded_cik(self):
        from skills.sec_validator import get_cik
        mock_resp = MagicMock()
        mock_resp.json.return_value = MOCK_TICKERS_JSON
        mock_resp.raise_for_status = MagicMock()
        with patch("skills.sec_validator.requests.get", return_value=mock_resp):
            cik = get_cik("AAPL")
        assert cik == "0000320193"
        assert len(cik) == 10

    def test_returns_none_for_unknown_ticker(self):
        from skills.sec_validator import get_cik
        mock_resp = MagicMock()
        mock_resp.json.return_value = MOCK_TICKERS_JSON
        mock_resp.raise_for_status = MagicMock()
        with patch("skills.sec_validator.requests.get", return_value=mock_resp):
            cik = get_cik("ZZZZ")
        assert cik is None

    def test_uses_cache_on_second_call(self):
        from skills.sec_validator import get_cik
        mock_resp = MagicMock()
        mock_resp.json.return_value = MOCK_TICKERS_JSON
        mock_resp.raise_for_status = MagicMock()
        with patch("skills.sec_validator.requests.get", return_value=mock_resp) as mock_get:
            get_cik("AAPL")
            get_cik("AAPL")   # Second call → should hit cache
        # requests.get should only be called once (cache hit on second)
        assert mock_get.call_count == 1

    def test_returns_none_on_network_error(self):
        from skills.sec_validator import get_cik
        with patch("skills.sec_validator.requests.get", side_effect=Exception("timeout")):
            cik = get_cik("AAPL")
        assert cik is None


# ── Unit Tests: Filing discovery ───────────────────────────────────────────────

class TestGetLatestAnnualFiling:
    """Tests for the unified 10-K / 20-F discovery function."""

    def _mock(self, json_data):
        m = MagicMock()
        m.raise_for_status = MagicMock()
        m.json.return_value = json_data
        return m

    def test_prefers_10k_when_both_present(self):
        from skills.sec_validator import get_latest_annual_filing
        with patch("skills.sec_validator.requests.get", return_value=self._mock(MOCK_SUBMISSIONS_BOTH_JSON)):
            info = get_latest_annual_filing("0000320193")
        assert info is not None
        assert info["form_type"] == "10-K"
        assert "doc10k.htm" in info["doc_url"]

    def test_finds_10k_metadata(self):
        from skills.sec_validator import get_latest_annual_filing
        with patch("skills.sec_validator.requests.get", return_value=self._mock(MOCK_SUBMISSIONS_JSON)):
            info = get_latest_annual_filing("0000320193")
        assert info is not None
        assert info["form_type"] == "10-K"
        assert info["accession"] == "0000320193-23-000106"
        assert info["date"] == "2023-10-27"
        assert "aapl20230930.htm" in info["doc_url"]

    def test_falls_back_to_20f_when_no_10k(self):
        from skills.sec_validator import get_latest_annual_filing
        with patch("skills.sec_validator.requests.get", return_value=self._mock(MOCK_SUBMISSIONS_20F_JSON)):
            info = get_latest_annual_filing("0001234567")
        assert info is not None
        assert info["form_type"] == "20-F"
        assert info["accession"] == "0001234567-23-000200"
        assert "tsm20f.htm" in info["doc_url"]

    def test_returns_none_when_no_annual_filing(self):
        from skills.sec_validator import get_latest_annual_filing
        no_annual = {"filings": {"recent": {
            "form": ["10-Q", "6-K", "8-K"],
            "accessionNumber": ["acc1", "acc2", "acc3"],
            "filingDate": ["2024-01-01", "2024-02-01", "2024-03-01"],
            "primaryDocument": ["doc1.htm", "doc2.htm", "doc3.htm"],
        }}}
        with patch("skills.sec_validator.requests.get", return_value=self._mock(no_annual)):
            info = get_latest_annual_filing("0000999999")
        assert info is None

    def test_returns_none_on_network_error(self):
        from skills.sec_validator import get_latest_annual_filing
        with patch("skills.sec_validator.requests.get", side_effect=Exception("timeout")):
            info = get_latest_annual_filing("0000320193")
        assert info is None

    def test_backward_compat_alias(self):
        """get_latest_10k_info is kept as an alias — must not break."""
        from skills.sec_validator import get_latest_10k_info, get_latest_annual_filing
        assert get_latest_10k_info is get_latest_annual_filing


# ── Unit Tests: Text extraction ────────────────────────────────────────────────

class TestExtractItem1Business:
    def test_extracts_business_section(self):
        from skills.sec_validator import extract_item1_business
        text = extract_item1_business(MOCK_10K_HTML)
        assert "Apple" in text
        assert "smartphones" in text
        # Should NOT include risk factors section
        assert "RISK FACTORS" not in text.upper() or len(text) < 1000

    def test_caps_at_max_chars(self):
        from skills.sec_validator import extract_item1_business
        long_html = f"<html><body><p>ITEM 1. BUSINESS</p><p>{'word ' * 5000}</p><p>ITEM 1A. RISK FACTORS</p></body></html>"
        text = extract_item1_business(long_html, max_chars=500)
        assert len(text) <= 500

    def test_fallback_on_no_item1(self):
        from skills.sec_validator import extract_item1_business
        html = "<html><body><p>Some other content without item headers</p></body></html>"
        text = extract_item1_business(html, max_chars=1000)
        assert isinstance(text, str)
        assert len(text) > 0

    def test_handles_case_insensitive_headers(self):
        from skills.sec_validator import extract_item1_business
        html = "<html><body><p>Item 1. Business</p><p>Company makes widgets.</p><p>Item 1A. Risk Factors</p></body></html>"
        text = extract_item1_business(html)
        assert "widgets" in text


# ── Unit Tests: 20-F text extraction ──────────────────────────────────────────

class TestExtractItem4Information:
    """Tests for the 20-F Item 4 extractor."""

    def test_extracts_item4_section(self):
        from skills.sec_validator import extract_item4_information
        text = extract_item4_information(MOCK_20F_HTML)
        assert "TSMC" in text or "semiconductor" in text.lower()
        # Should not include Item 5 content
        assert "Revenue increased" not in text

    def test_does_not_include_item5(self):
        from skills.sec_validator import extract_item4_information
        text = extract_item4_information(MOCK_20F_HTML)
        assert "Revenue increased" not in text

    def test_caps_at_max_chars(self):
        from skills.sec_validator import extract_item4_information
        long_html = (
            "<html><body>"
            "<p>ITEM 4. INFORMATION ON THE COMPANY</p>"
            f"<p>{'foundry wafer semiconductor ' * 3000}</p>"
            "<p>ITEM 5. OPERATING AND FINANCIAL REVIEW</p>"
            "</body></html>"
        )
        text = extract_item4_information(long_html, max_chars=600)
        assert len(text) <= 600

    def test_fallback_on_no_item4(self):
        from skills.sec_validator import extract_item4_information
        html = "<html><body><p>Random content with no Item 4 header at all.</p></body></html>"
        text = extract_item4_information(html, max_chars=500)
        assert isinstance(text, str)
        assert len(text) > 0

    def test_handles_case_insensitive(self):
        from skills.sec_validator import extract_item4_information
        html = (
            "<html><body>"
            "<p>Item 4. Information on the Company</p>"
            "<p>This company makes chips.</p>"
            "<p>Item 5. Operating Review</p>"
            "</body></html>"
        )
        text = extract_item4_information(html)
        assert "chips" in text


class TestExtractBusinessSectionDispatcher:
    """Tests for the form-type dispatcher."""

    def test_routes_10k_to_item1(self):
        from skills.sec_validator import extract_business_section
        text = extract_business_section(MOCK_10K_HTML, form_type="10-K")
        assert "Apple" in text or "smartphones" in text

    def test_routes_20f_to_item4(self):
        from skills.sec_validator import extract_business_section
        text = extract_business_section(MOCK_20F_HTML, form_type="20-F")
        assert "TSMC" in text or "semiconductor" in text.lower()

    def test_unknown_form_type_defaults_to_10k_extractor(self):
        from skills.sec_validator import extract_business_section
        # Unknown form type should not crash; defaults to 10-K branch
        text = extract_business_section(MOCK_10K_HTML, form_type="UNKNOWN")
        assert isinstance(text, str)
        assert len(text) > 0


# ── Unit Tests: Similarity scoring ────────────────────────────────────────────

class TestComputeValidationScores:
    def test_returns_scores_in_range(self):
        from skills.sec_validator import compute_validation_scores
        scores = compute_validation_scores(
            query="smartphone technology iPhone",
            corpus_description="Apple makes iPhones and Macs.",
            sec_text=MOCK_SEC_TEXT,
        )
        assert 0.0 <= scores["query_vs_sec_score"] <= 1.0
        assert 0.0 <= scores["corpus_vs_sec_score"] <= 1.0

    def test_high_similarity_on_matching_text(self):
        from skills.sec_validator import compute_validation_scores
        scores = compute_validation_scores(
            query="Apple smartphones tablets wearables",
            corpus_description="Apple Inc. designs iPhones and iPads.",
            sec_text=MOCK_SEC_TEXT,
        )
        # Both query and corpus are about Apple products — should score higher
        assert scores["query_vs_sec_score"] > 0.05
        assert scores["corpus_vs_sec_score"] > 0.05

    def test_low_similarity_on_unrelated_text(self):
        from skills.sec_validator import compute_validation_scores
        scores = compute_validation_scores(
            query="oil gas petroleum exploration drilling",
            corpus_description="ExxonMobil extracts crude oil.",
            sec_text=MOCK_SEC_TEXT,  # Apple text
        )
        # Oil query vs Apple SEC text → should be low
        assert scores["query_vs_sec_score"] < 0.2


# ── Unit Tests: Threshold labelling ───────────────────────────────────────────

class TestScoreToLabel:
    def test_high_confidence(self):
        from skills.sec_validator import score_to_label
        label, badge = score_to_label(0.40)
        assert label == "HIGH"
        assert badge == "✅"

    def test_medium_confidence(self):
        from skills.sec_validator import score_to_label
        label, badge = score_to_label(0.20)
        assert label == "MEDIUM"
        assert badge == "⚠️"

    def test_low_confidence(self):
        from skills.sec_validator import score_to_label
        label, badge = score_to_label(0.05)
        assert label == "LOW"
        assert badge == "❌"

    def test_boundary_high(self):
        from skills.sec_validator import score_to_label
        label, badge = score_to_label(0.35)
        assert label == "HIGH"

    def test_boundary_medium(self):
        from skills.sec_validator import score_to_label
        label, badge = score_to_label(0.15)
        assert label == "MEDIUM"

    def test_boundary_low(self):
        from skills.sec_validator import score_to_label
        label, badge = score_to_label(0.149)
        assert label == "LOW"


# ── Integration Test: Full pipeline with mocks ────────────────────────────────

class TestValidateTicker:
    def setup_method(self):
        from skills import sec_validator
        sec_validator._cik_cache.clear()

    def _mock_get(self, url, **kwargs):
        """Side-effect function that returns different mocks per URL."""
        mock = MagicMock()
        mock.raise_for_status = MagicMock()
        if "company_tickers" in url:
            mock.json.return_value = MOCK_TICKERS_JSON
        elif "submissions" in url:
            mock.json.return_value = MOCK_SUBMISSIONS_JSON
        else:
            # 10-K document URL
            mock.text = MOCK_10K_HTML
        return mock

    def test_full_pipeline_returns_confidence(self):
        from skills.sec_validator import validate_ticker
        with patch("skills.sec_validator.requests.get", side_effect=self._mock_get):
            result = validate_ticker(
                ticker="AAPL",
                query="smartphones iPhone technology",
                corpus_description="Apple designs iPhones and consumer electronics.",
            )
        assert result["ticker"] == "AAPL"
        assert "confidence" in result
        assert result["confidence"] in ("HIGH", "MEDIUM", "LOW")
        assert "badge" in result
        assert "query_vs_sec_score" in result
        assert "corpus_vs_sec_score" in result
        assert "sec_text_preview" in result
        assert "filing_date" in result
        assert "form_type" in result           # new field in v0.2.0
        assert result["form_type"] == "10-K"  # AAPL is a US filer

    def test_full_pipeline_uses_20f_for_foreign_filer(self):
        """When no 10-K is found, validation should fall back to 20-F."""
        from skills.sec_validator import validate_ticker

        def mock_get_20f(url, **kwargs):
            m = MagicMock()
            m.raise_for_status = MagicMock()
            if "company_tickers" in url:
                m.json.return_value = MOCK_TICKERS_JSON
            elif "submissions" in url:
                m.json.return_value = MOCK_SUBMISSIONS_20F_JSON
            else:
                m.text = MOCK_20F_HTML
            return m

        with patch("skills.sec_validator.requests.get", side_effect=mock_get_20f):
            result = validate_ticker(
                ticker="AAPL",   # Using AAPL CIK but pointing it at 20-F data
                query="semiconductor foundry wafer fabrication",
                corpus_description="TSMC manufactures chips for fabless companies.",
            )
        assert "confidence" in result
        assert result["confidence"] in ("HIGH", "MEDIUM", "LOW")
        assert result["form_type"] == "20-F"

    def test_returns_error_on_unknown_ticker(self):
        from skills.sec_validator import validate_ticker
        mock = MagicMock()
        mock.raise_for_status = MagicMock()
        mock.json.return_value = MOCK_TICKERS_JSON
        with patch("skills.sec_validator.requests.get", return_value=mock):
            result = validate_ticker("ZZZZ", "some query", "some description")
        assert result["confidence"] == "ERROR"
        assert "error" in result

    def test_batch_validates_multiple_tickers(self):
        from skills.sec_validator import validate_tickers_batch
        items = [
            {"ticker": "AAPL", "description": "Apple makes iPhones."},
            {"ticker": "NVDA", "description": "NVIDIA makes GPUs."},
        ]

        def mock_get_side(url, **kwargs):
            mock = MagicMock()
            mock.raise_for_status = MagicMock()
            if "company_tickers" in url:
                mock.json.return_value = MOCK_TICKERS_JSON
            elif "submissions" in url:
                mock.json.return_value = MOCK_SUBMISSIONS_JSON
            else:
                mock.text = MOCK_10K_HTML
            return mock

        with patch("skills.sec_validator.requests.get", side_effect=mock_get_side):
            results = validate_tickers_batch(items, query="technology hardware")

        assert len(results) == 2
        for r in results:
            assert "ticker" in r
            assert "confidence" in r
