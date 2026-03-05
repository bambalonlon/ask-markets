"""
SK-01: Data Ingestion
Version: 0.4.0
Fetches company descriptions and fundamentals for the top 100 S&P 500 tickers.

Source priority per ticker:
  1. yfinance  (primary, with exponential-backoff retry on 429)
  2. Seeking Alpha public API  (/api/v3/symbols/{ticker}/profile)
  3. Seeking Alpha page HTML   (__NEXT_DATA__ JSON embedded in page)
  4. Graceful skip             (ticker excluded from corpus)

Change log:
  0.4.0 - Added Seeking Alpha fallback (API + page scraper).
  0.3.0 - Added retry/backoff; randomised delay; yfinance session warm-up.
  0.2.0 - Initial implementation.
"""
import json
import random
import time
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from typing import Optional

from config import TOP_100_SP500, CORPUS_PATH
from skills.logger import log_action, _log

# ── Retry config ───────────────────────────────────────────────────────────────
_BACKOFF_BASE = 10   # seconds; doubles on each retry
_MAX_RETRIES  = 4

_SA_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Referer": "https://seekingalpha.com/",
    "Connection": "keep-alive",
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "too many requests" in msg or "rate limit" in msg


def _is_poisoned_info(info: dict) -> bool:
    """Detect a yfinance response where the crumb itself was a 429 error message."""
    return not info or (
        not info.get("shortName")
        and not info.get("longName")
        and not info.get("longBusinessSummary")
    )


# ── Source 1: yfinance ─────────────────────────────────────────────────────────

def _fetch_yfinance(ticker: str) -> Optional[dict]:
    """
    Fetch company info via yfinance with exponential-backoff retry on rate limits.
    Returns a full instrument dict, or None if all attempts fail.
    """
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            info = yf.Ticker(ticker).info

            if _is_poisoned_info(info):
                if attempt < _MAX_RETRIES:
                    wait = _BACKOFF_BASE * (2 ** (attempt - 1)) + random.uniform(0, 3)
                    _log.warning(
                        "yfinance: empty/poisoned response for %s (crumb 429?), "
                        "waiting %.1fs (attempt %d/%d)",
                        ticker, wait, attempt, _MAX_RETRIES,
                    )
                    time.sleep(wait)
                    continue
                return None

            description = info.get("longBusinessSummary", "") or ""
            if not description:
                description = (
                    f"{info.get('shortName', ticker)} operates in the "
                    f"{info.get('sector', 'Unknown')} sector."
                )

            record = {
                "ticker":     ticker,
                "name":       info.get("shortName") or info.get("longName") or ticker,
                "sector":     info.get("sector")    or "Unknown",
                "industry":   info.get("industry")  or "Unknown",
                "market_cap": info.get("marketCap") or 0,
                "pe_ratio":   info.get("trailingPE") or 0.0,
                "description": description,
                "country":    info.get("country")   or "US",
                "source":     "yfinance",
            }
            _log.info("yfinance: fetched %s (%s)", ticker, record["name"])
            return record

        except Exception as exc:
            if _is_rate_limit_error(exc) and attempt < _MAX_RETRIES:
                wait = _BACKOFF_BASE * (2 ** (attempt - 1)) + random.uniform(0, 3)
                _log.warning(
                    "yfinance: rate-limited on %s, waiting %.1fs (attempt %d/%d)",
                    ticker, wait, attempt, _MAX_RETRIES,
                )
                time.sleep(wait)
            else:
                _log.warning("yfinance: failed for %s: %s", ticker, exc)
                return None

    _log.warning("yfinance: giving up on %s after %d attempts", ticker, _MAX_RETRIES)
    return None


# ── Source 2: Seeking Alpha ────────────────────────────────────────────────────

def _fetch_seekingalpha_description(ticker: str, timeout: int = 15) -> str:
    """
    Try to fetch the company description from Seeking Alpha.
    Returns description string (possibly empty) — never raises.

    Strategy 1: Public JSON API  → /api/v3/symbols/{ticker}/profile
    Strategy 2: Page HTML        → parse __NEXT_DATA__ script tag
    """
    # -- Strategy 1: SA public API --------------------------------------------
    try:
        api_url = f"https://seekingalpha.com/api/v3/symbols/{ticker}/profile"
        r = requests.get(api_url, headers=_SA_HEADERS, timeout=timeout)
        if r.status_code == 200:
            payload = r.json()
            desc = (
                payload.get("data", {})
                       .get("attributes", {})
                       .get("description", "")
            )
            if desc and len(desc) > 50:
                _log.info("SA API: fetched description for %s (%d chars)", ticker, len(desc))
                return desc.strip()
    except Exception as e:
        _log.debug("SA API failed for %s: %s", ticker, e)

    # -- Strategy 2: __NEXT_DATA__ JSON embedded in page HTML -----------------
    try:
        page_url = f"https://seekingalpha.com/symbol/{ticker}"
        r = requests.get(page_url, headers=_SA_HEADERS, timeout=timeout)
        if r.status_code == 200:
            soup = BeautifulSoup(r.text, "html.parser")
            script = soup.find("script", {"id": "__NEXT_DATA__"})
            if script and script.string:
                data = json.loads(script.string)
                # Walk candidate paths — SA page structure may vary
                candidate_paths = [
                    ["props", "pageProps", "profileData", "description"],
                    ["props", "pageProps", "profile", "description"],
                    ["props", "pageProps", "companyProfile", "description"],
                    ["props", "initialState", "profile", "description"],
                ]
                for path in candidate_paths:
                    node = data
                    for key in path:
                        node = node.get(key, {}) if isinstance(node, dict) else {}
                    if isinstance(node, str) and len(node) > 50:
                        _log.info(
                            "SA __NEXT_DATA__: fetched description for %s (%d chars)",
                            ticker, len(node),
                        )
                        return node.strip()
        else:
            _log.debug(
                "SA page returned HTTP %d for %s (may be Cloudflare-blocked)",
                r.status_code, ticker,
            )
    except Exception as e:
        _log.debug("SA page scrape failed for %s: %s", ticker, e)

    return ""


def _fetch_seekingalpha(ticker: str) -> Optional[dict]:
    """
    Build a partial instrument dict using Seeking Alpha as the data source.
    Only description is reliably available; fundamentals default to 0/Unknown.
    Returns None if no description could be retrieved.
    """
    desc = _fetch_seekingalpha_description(ticker)
    if not desc:
        _log.warning("SA: no description found for %s", ticker)
        return None

    return {
        "ticker":      ticker,
        "name":        ticker,          # SA API doesn't always expose name easily
        "sector":      "Unknown",
        "industry":    "Unknown",
        "market_cap":  0,
        "pe_ratio":    0.0,
        "description": desc,
        "country":     "Unknown",
        "source":      "seekingalpha",
    }


# ── Public API ─────────────────────────────────────────────────────────────────

def fetch_instrument(ticker: str) -> Optional[dict]:
    """
    Fetch company info for a single ticker.
    Tries yfinance first, then Seeking Alpha as fallback.
    Returns None only if all sources fail.
    """
    # Source 1: yfinance
    record = _fetch_yfinance(ticker)
    if record:
        log_action(None, "fetch_instrument", f"ticker={ticker} source=yfinance", "success")
        return record

    # Source 2: Seeking Alpha
    _log.info("Falling back to Seeking Alpha for %s...", ticker)
    record = _fetch_seekingalpha(ticker)
    if record:
        log_action(None, "fetch_instrument", f"ticker={ticker} source=seekingalpha", "success")
        return record

    # All sources exhausted
    log_action(
        None, "fetch_instrument",
        f"ticker={ticker} error=all sources exhausted", "error",
    )
    return None


def build_corpus(
    tickers: list[str] = TOP_100_SP500,
    delay: float = 1.5,
) -> list[dict]:
    """
    Fetch all tickers and return list of instrument dicts.
    Writes result to CORPUS_PATH as JSON.

    delay: base seconds between requests (actual = delay ± 0.5s jitter).
    """
    _log.info("Warming up yfinance session (3s)...")
    time.sleep(3)

    instruments = []
    for i, ticker in enumerate(tickers, 1):
        _log.info("Ingesting %d/%d: %s", i, len(tickers), ticker)
        record = fetch_instrument(ticker)
        if record:
            instruments.append(record)
        jitter = random.uniform(-0.5, 0.5)
        time.sleep(max(0.5, delay + jitter))

    with open(CORPUS_PATH, "w", encoding="utf-8") as f:
        json.dump(instruments, f, indent=2, ensure_ascii=False)
    log_action(
        None, "build_corpus",
        f"fetched={len(instruments)}/{len(tickers)}", "success",
    )
    _log.info("Corpus saved: %d instruments → %s", len(instruments), CORPUS_PATH)
    return instruments


def load_corpus() -> list[dict]:
    """Load the pre-built corpus from disk."""
    if not CORPUS_PATH.exists():
        raise FileNotFoundError(
            f"Corpus not found at {CORPUS_PATH}. Run build_corpus.py first."
        )
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)
