"""
One-time corpus builder script.
Run: python build_corpus.py
Fetches top 100 S&P 500 tickers via yfinance (Seeking Alpha fallback),
then builds dense semantic embeddings with BAAI/bge-small-en-v1.5.
Version: 0.4.0

Notes:
  - Step 1 (data fetch): ~3-5 min, 1.5s delay per ticker + backoff on rate limits.
  - Step 2 (embedding): first run downloads the BGE model (~130 MB, cached locally).
    Encoding 100 descriptions takes ~1-2 min on CPU.
  - Close the FastAPI server before running to avoid Yahoo Finance rate-limit contention.
"""
import sys
from skills.logger import init_db, _log
from skills.data_ingestion import build_corpus, load_corpus
from skills.embedding_builder import build_dense_index
from config import CORPUS_PATH, TOP_100_SP500


def main():
    init_db()
    _log.info("=== Ask Markets Corpus Builder v0.4.0 ===")
    print("\n  Tip: close the FastAPI server before running this to avoid rate limits.\n")

    if CORPUS_PATH.exists():
        ans = input(f"Corpus already exists at {CORPUS_PATH}. Rebuild? [y/N] ")
        if ans.strip().lower() != "y":
            _log.info("Using existing corpus.")
            instruments = load_corpus()
        else:
            instruments = build_corpus(TOP_100_SP500)
    else:
        instruments = build_corpus(TOP_100_SP500)

    if not instruments:
        print("\n  ERROR: No instruments were fetched. This is usually caused by Yahoo Finance")
        print("  rate-limiting. Wait 5-10 minutes, then run python build_corpus.py again.\n")
        sys.exit(1)

    _log.info("Building dense semantic index over %d instruments…", len(instruments))
    print(f"\n  Building dense embeddings for {len(instruments)} tickers…")
    print("  (First run: downloads BAAI/bge-small-en-v1.5 model, ~130 MB)\n")
    build_dense_index(instruments)

    _log.info("=== Corpus build complete (%d tickers). Start the server with start.bat ===", len(instruments))
    print(f"\n  Done! {len(instruments)}/100 tickers indexed with dense embeddings.\n")


if __name__ == "__main__":
    main()
