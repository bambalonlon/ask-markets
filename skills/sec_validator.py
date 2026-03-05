"""
SK-09: SEC Annual Filing Validation
Version: 0.2.0
Last Updated: 2026-03-04

Validates Ask Markets search results against SEC EDGAR annual filings.

Filing type resolution (automatic):
  10-K  → US domestic filers       → extracts Item 1 "Business"
  20-F  → Foreign private issuers  → extracts Item 4 "Information on the Company"
  The system tries 10-K first; if not found, falls back to 20-F automatically.

For a given ticker and user query, fetches the annual filing from EDGAR,
extracts the business description section, builds a TF-IDF embedding, and
computes cosine similarity against:
  (a) the original user query      → query_vs_sec_score  (primary)
  (b) the yfinance corpus text     → corpus_vs_sec_score (data quality signal)

Validation confidence thresholds (TF-IDF cosine similarity, conservative scale):
  HIGH   >= 0.35  → ✅ Strong confirmation
  MEDIUM >= 0.15  → ⚠️  Plausible match
  LOW    <  0.15  → ❌ Weak — flag for review
"""

import re
import time
import requests
from typing import Optional
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from skills.logger import log_action, _log

# ── Constants ─────────────────────────────────────────────────────────────────
EDGAR_BASE = "https://data.sec.gov"
EDGAR_ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

HEADERS = {
    "User-Agent": "AskMarkets research-tool oferyym@gmail.com",
    "Accept-Encoding": "gzip, deflate",
}

THRESHOLDS = {
    "HIGH": 0.35,
    "MEDIUM": 0.15,
}

# Module-level CIK cache so we don't re-fetch the full ticker map repeatedly
_cik_cache: dict[str, str] = {}


# ── CIK Resolution ─────────────────────────────────────────────────────────────
def get_cik(ticker: str) -> Optional[str]:
    """
    Resolve a ticker symbol to a zero-padded 10-digit SEC CIK number.
    Uses module-level cache after the first fetch.
    Returns None if ticker is not found.
    """
    ticker_upper = ticker.upper()
    if ticker_upper in _cik_cache:
        return _cik_cache[ticker_upper]

    try:
        _log.info("[SK-09] Fetching CIK map from EDGAR for %s", ticker_upper)
        r = requests.get(TICKERS_URL, headers=HEADERS, timeout=15)
        r.raise_for_status()
        data = r.json()
        for entry in data.values():
            t = entry.get("ticker", "").upper()
            cik = str(entry.get("cik_str", "")).zfill(10)
            _cik_cache[t] = cik  # Populate cache for all tickers
        result = _cik_cache.get(ticker_upper)
        _log.info("[SK-09] CIK for %s: %s", ticker_upper, result)
        return result
    except Exception as exc:
        _log.warning("[SK-09] Failed to fetch CIK for %s: %s", ticker_upper, exc)
        log_action(None, "sec_get_cik", f"ticker={ticker_upper} error={exc}", "error")
        return None


# ── Filing Discovery ───────────────────────────────────────────────────────────
#
# Priority order: 10-K (US domestic filer) → 20-F (foreign private issuer)
# Both are annual filings covering the same ground; the business description
# section lives at different Item numbers in each form type.
#
ANNUAL_FORM_PRIORITY = ["10-K", "20-F"]


def get_latest_annual_filing(cik: str) -> Optional[dict]:
    """
    Fetch the EDGAR submissions JSON for a CIK and return metadata for the
    most recent annual filing (10-K or 20-F), with 10-K preferred.

    Returns a dict with keys:
        form_type   — "10-K" or "20-F"
        accession   — raw accession number e.g. "0000320193-23-000106"
        date        — filing date string e.g. "2023-10-27"
        doc_url     — full URL to the primary HTML document
        cik         — the zero-padded CIK

    Returns None if neither 10-K nor 20-F is found.
    """
    try:
        url = f"{EDGAR_BASE}/submissions/CIK{cik}.json"
        _log.info("[SK-09] Fetching submissions for CIK %s", cik)
        r = requests.get(url, headers=HEADERS, timeout=15)
        r.raise_for_status()
        data = r.json()

        filings      = data.get("filings", {}).get("recent", {})
        forms        = filings.get("form", [])
        accessions   = filings.get("accessionNumber", [])
        dates        = filings.get("filingDate", [])
        primary_docs = filings.get("primaryDocument", [])

        # Index the first occurrence of each target form type
        found: dict[str, dict] = {}
        for i, form in enumerate(forms):
            if form in ANNUAL_FORM_PRIORITY and form not in found:
                acc_raw   = accessions[i]
                acc_clean = acc_raw.replace("-", "")
                cik_int   = int(cik)
                primary   = primary_docs[i] if i < len(primary_docs) else ""
                found[form] = {
                    "form_type":  form,
                    "accession":  acc_raw,
                    "date":       dates[i],
                    "doc_url":    f"{EDGAR_ARCHIVES}/{cik_int}/{acc_clean}/{primary}",
                    "cik":        cik,
                }
            if len(found) == len(ANNUAL_FORM_PRIORITY):
                break  # No need to scan further once both form types located

        # Return in priority order: 10-K first, then 20-F
        for form_type in ANNUAL_FORM_PRIORITY:
            if form_type in found:
                info = found[form_type]
                _log.info(
                    "[SK-09] Using %s for CIK %s: %s filed %s",
                    info["form_type"], cik, info["accession"], info["date"],
                )
                return info

        _log.warning("[SK-09] No 10-K or 20-F found in recent filings for CIK %s", cik)
        return None

    except Exception as exc:
        _log.warning("[SK-09] Failed to get annual filing for CIK %s: %s", cik, exc)
        log_action(None, "sec_get_filing", f"cik={cik} error={exc}", "error")
        return None


# Keep old name as an alias so existing callers aren't broken during transition
get_latest_10k_info = get_latest_annual_filing


# ── Document Fetching & Text Extraction ────────────────────────────────────────
def fetch_filing_html(doc_url: str) -> Optional[str]:
    """Download the primary filing document HTML. Returns raw HTML string or None."""
    try:
        _log.info("[SK-09] Fetching filing document: %s", doc_url)
        r = requests.get(doc_url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        return r.text
    except Exception as exc:
        _log.warning("[SK-09] Failed to fetch filing document %s: %s", doc_url, exc)
        log_action(None, "sec_fetch_doc", f"url={doc_url} error={exc}", "error")
        return None


# Keep old name as alias
fetch_10k_html = fetch_filing_html


def _html_to_clean_text(html_content: str) -> str:
    """Shared HTML → flat text cleaner used by both 10-K and 20-F extractors."""
    soup = BeautifulSoup(html_content, "html.parser")
    for tag in soup(["script", "style", "table"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    return re.sub(r"\s{2,}", " ", text)


def extract_item1_business(html_content: str, max_chars: int = 8000) -> str:
    """
    Extract 'Item 1. Business' section from a 10-K filing.

    10-K structure:
      Item 1.  Business        ← target section
      Item 1A. Risk Factors    ← stop here
      Item 2.  Properties

    Returns cleaned text capped at max_chars characters.
    Falls back to the first max_chars of the document body if no header match.
    """
    raw_text = _html_to_clean_text(html_content)

    patterns = [
        # Precise: stop at Item 1A or Item 2 word boundary
        r"ITEM\s+1[\.\s]+BUSINESS\b(.*?)(?=ITEM\s+1A\b|ITEM\s+2\b)",
        r"Item\s+1[\.\s]+Business\b(.*?)(?=Item\s+1A\b|Item\s+2\b)",
        r"ITEM\s+1[\.\s]+BUSINESS\b(.*?)(?=ITEM\s+1A|ITEM\s+2)",
        r"Item\s+1[\.\s]+Business\b(.*?)(?=Item\s+1A|Item\s+2)",
        # Broader: any subsequent item number
        r"ITEM\s+1[\.\s]+BUSINESS\b(.*?)(?=ITEM\s+[2-9]\b)",
        r"Item\s+1[\.\s]+Business\b(.*?)(?=Item\s+[2-9]\b)",
    ]

    for pattern in patterns:
        match = re.search(pattern, raw_text, re.IGNORECASE | re.DOTALL)
        if match:
            extracted = match.group(1).strip()
            if len(extracted) > 300:
                _log.info("[SK-09] 10-K: extracted Item 1 Business (%d chars)", len(extracted))
                return extracted[:max_chars]

    _log.warning("[SK-09] 10-K: could not isolate Item 1 Business; using text prefix")
    return raw_text[:max_chars]


def extract_item4_information(html_content: str, max_chars: int = 8000) -> str:
    """
    Extract the business description section from a 20-F filing.

    20-F structure (foreign private issuers):
      Item 1.  Identity of Directors …
      Item 2.  Offer Statistics …
      Item 3.  Key Information
      Item 4.  Information on the Company   ← target (equiv. of 10-K Item 1)
        4.A  History and Development
        4.B  Business Overview              ← richest sub-section
        4.C  Organizational Structure
      Item 4A. Unresolved Staff Comments
      Item 5.  Operating and Financial Review (MD&A)

    Strategy: try the full Item 4 block first, then fall back to the
    '4.B Business Overview' sub-section, then plain text prefix.
    """
    raw_text = _html_to_clean_text(html_content)

    patterns = [
        # Full Item 4 block: stop at Item 4A or Item 5
        r"ITEM\s+4[\.\s]+INFORMATION\s+ON\s+THE\s+COMPANY\b(.*?)(?=ITEM\s+4A\b|ITEM\s+5\b)",
        r"Item\s+4[\.\s]+Information\s+on\s+the\s+Company\b(.*?)(?=Item\s+4A\b|Item\s+5\b)",
        r"ITEM\s+4[\.\s]+INFORMATION\s+ON\s+THE\s+COMPANY\b(.*?)(?=ITEM\s+[5-9]\b)",
        r"Item\s+4[\.\s]+Information\s+on\s+the\s+Company\b(.*?)(?=Item\s+[5-9]\b)",
        # Sub-section 4.B Business Overview only (richer semantic content)
        r"4\s*[\.·]\s*B[\.\s]+Business\s+Overview\b(.*?)(?=4\s*[\.·]\s*C\b|ITEM\s+5\b|Item\s+5\b)",
        # Broadest fallback: anything after "Information on the Company"
        r"Information\s+on\s+the\s+Company\b(.*?)(?=ITEM\s+5\b|Item\s+5\b)",
    ]

    for pattern in patterns:
        match = re.search(pattern, raw_text, re.IGNORECASE | re.DOTALL)
        if match:
            extracted = match.group(1).strip()
            if len(extracted) > 300:
                _log.info("[SK-09] 20-F: extracted Item 4 Information (%d chars)", len(extracted))
                return extracted[:max_chars]

    _log.warning("[SK-09] 20-F: could not isolate Item 4 Information; using text prefix")
    return raw_text[:max_chars]


def extract_business_section(html_content: str, form_type: str, max_chars: int = 8000) -> str:
    """
    Dispatcher: route to the correct extraction function based on filing type.

    Args:
        html_content: Raw HTML of the primary filing document
        form_type:    "10-K" or "20-F"
        max_chars:    Maximum characters to return

    Returns the extracted business description text.
    """
    if form_type == "20-F":
        return extract_item4_information(html_content, max_chars)
    else:
        # Default: 10-K (also handles any unexpected form types gracefully)
        return extract_item1_business(html_content, max_chars)


# ── Similarity Scoring ─────────────────────────────────────────────────────────
def compute_validation_scores(
    query: str,
    corpus_description: str,
    sec_text: str,
) -> dict:
    """
    Compute TF-IDF cosine similarity between:
      - query vs. SEC Item 1 text
      - corpus description vs. SEC Item 1 text

    Returns a dict with both scores.
    """
    documents = [query, corpus_description, sec_text]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(documents)

    query_vec  = matrix[0]
    corpus_vec = matrix[1]
    sec_vec    = matrix[2]

    query_vs_sec  = float(cosine_similarity(query_vec,  sec_vec)[0][0])
    corpus_vs_sec = float(cosine_similarity(corpus_vec, sec_vec)[0][0])

    return {
        "query_vs_sec_score":  round(query_vs_sec,  4),
        "corpus_vs_sec_score": round(corpus_vs_sec, 4),
    }


def score_to_label(score: float) -> tuple[str, str]:
    """Map a similarity score to a (confidence_label, badge_emoji) tuple."""
    if score >= THRESHOLDS["HIGH"]:
        return "HIGH", "✅"
    elif score >= THRESHOLDS["MEDIUM"]:
        return "MEDIUM", "⚠️"
    else:
        return "LOW", "❌"


# ── Main Validation Entrypoint ─────────────────────────────────────────────────
def validate_ticker(
    ticker: str,
    query: str,
    corpus_description: str,
    user_id: int | None = None,
) -> dict:
    """
    Full validation pipeline for a single ticker.

    Args:
        ticker:              The matched ticker to validate (e.g., "AAPL")
        query:               The original user query string
        corpus_description:  The yfinance description stored in our corpus for this ticker
        user_id:             Optional user ID for audit logging

    Returns dict with:
        ticker, filing_date, query_vs_sec_score, corpus_vs_sec_score,
        confidence, badge, sec_text_preview, thresholds, error (if any)
    """
    t0 = time.perf_counter()
    _log.info("[SK-09] Starting validation for ticker=%s", ticker)
    log_action(user_id, "sec_validate_start", f"ticker={ticker} query={query!r:.50}", "success")

    # Step 1: CIK resolution
    cik = get_cik(ticker)
    if not cik:
        err = f"CIK not found for ticker '{ticker}'"
        log_action(user_id, "sec_validate", f"ticker={ticker} {err}", "error")
        return {"ticker": ticker, "error": err, "confidence": "ERROR", "badge": "❓"}

    # Step 2: Latest annual filing metadata (10-K preferred; 20-F fallback)
    filing_info = get_latest_annual_filing(cik)
    if not filing_info:
        err = f"No 10-K or 20-F filing found for '{ticker}' (CIK={cik})"
        log_action(user_id, "sec_validate", f"ticker={ticker} {err}", "error")
        return {"ticker": ticker, "error": err, "confidence": "ERROR", "badge": "❓"}

    form_type = filing_info["form_type"]   # "10-K" or "20-F"

    # Step 3: Fetch filing HTML
    html = fetch_filing_html(filing_info["doc_url"])
    if not html:
        err = f"Failed to download {form_type} document for '{ticker}'"
        log_action(user_id, "sec_validate", f"ticker={ticker} {err}", "error")
        return {"ticker": ticker, "error": err, "confidence": "ERROR", "badge": "❓"}

    # Step 4: Extract business description (routing depends on form type)
    sec_text = extract_business_section(html, form_type)

    # Step 5: Compute similarity scores
    scores = compute_validation_scores(query, corpus_description, sec_text)
    primary_score = scores["query_vs_sec_score"]
    confidence, badge = score_to_label(primary_score)

    latency_ms = int((time.perf_counter() - t0) * 1000)

    result = {
        "ticker":               ticker,
        "form_type":            form_type,            # "10-K" or "20-F"
        "filing_date":          filing_info["date"],
        "filing_url":           filing_info["doc_url"],
        "query_vs_sec_score":   scores["query_vs_sec_score"],
        "corpus_vs_sec_score":  scores["corpus_vs_sec_score"],
        "confidence":           confidence,
        "badge":                badge,
        "sec_text_preview":     sec_text[:400].replace("\n", " "),
        "thresholds":           THRESHOLDS,
        "latency_ms":           latency_ms,
    }

    log_action(
        user_id,
        "sec_validate_complete",
        f"ticker={ticker} confidence={confidence} score={primary_score:.3f} latency={latency_ms}ms",
        "success",
    )
    _log.info(
        "[SK-09] Validation complete: ticker=%s confidence=%s score=%.3f latency=%dms",
        ticker, confidence, primary_score, latency_ms,
    )
    return result


def validate_tickers_batch(
    tickers_with_descriptions: list[dict],
    query: str,
    user_id: int | None = None,
) -> list[dict]:
    """
    Validate a list of tickers in sequence.
    Each item in tickers_with_descriptions must have: 'ticker', 'description'.
    Returns list of validation result dicts.
    """
    results = []
    for item in tickers_with_descriptions:
        ticker = item.get("ticker", "")
        desc   = item.get("description", "")
        result = validate_ticker(ticker, query, desc, user_id=user_id)
        results.append(result)
    return results
