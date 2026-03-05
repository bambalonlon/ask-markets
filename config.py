"""
Ask Markets – Configuration
Version: 0.4.0
"""
import os
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).parent

# ── Data directory ─────────────────────────────────────────────────────────────
# Corpus files (JSON, pickle) stay project-relative so they're easy to find.
# The SQLite DB is placed in the user's home dir to avoid disk I/O errors on
# network/cloud-synced mounts (OneDrive, Dropbox, network shares) where SQLite
# cannot acquire the byte-range locks it needs.
_project_data = BASE_DIR / "data"
_project_data.mkdir(exist_ok=True)

# Local writable dir for the database — never on a synced/mounted filesystem
_local_data = Path.home() / ".ask_markets"
_local_data.mkdir(exist_ok=True)

DATA_DIR             = _project_data          # corpus, index files
DB_PATH              = _local_data / "ask_markets.db"
CORPUS_PATH          = DATA_DIR / "corpus.json"

# ── Dense embedding paths (SK-02 v0.4.0) ────────────────────────────────────
DENSE_EMBEDDINGS_PATH = DATA_DIR / "dense_embeddings.npy"  # (N, 384) float32
DENSE_META_PATH       = DATA_DIR / "dense_meta.json"       # ticker order + sentence embeddings

# ── Model names (downloaded once from HuggingFace, cached locally) ──────────
EMBED_MODEL_NAME        = "BAAI/bge-small-en-v1.5"            # 384-dim, ~130 MB
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # ~90 MB

# ── Search config ────────────────────────────────────────────────────────────
CROSS_ENCODER_CANDIDATES = 20    # dense retrieval pool before cross-encoder reranks
SEMANTIC_MATCH_THRESHOLD = 0.25  # min cosine sim to display a semantic phrase match in UI
                                  # (lower than SIM_RELEVANCE_GATE so something shows for every
                                  #  relevant result; was 0.40 before v0.4.2)
SEMANTIC_MATCH_MAX       = 3     # max phrase matches shown per result

# Minimum BGE cosine similarity a candidate must have before fundamentals
# boosts (market cap, sector) are allowed to affect its final_score.
# Below this threshold the candidate is labelled "Semantically irrelevant"
# and assigned final_score = 0.0, preventing large-cap noise in results.
SIM_RELEVANCE_GATE = 0.35

# Dynamic relevance gate gap.
# At search time we compute: effective_gate = max(SIM_RELEVANCE_GATE, top_sim − TOP_K_GAP)
# This raises the gate automatically when all candidates cluster tightly in
# similarity space (e.g. short queries like "food delivery") so off-topic
# large-caps are pruned even if they technically exceed the static 0.35 floor.
# Example: top_sim=0.72 → gate = max(0.35, 0.72−0.10) = 0.62
TOP_K_GAP = 0.10

# ── Legacy TF-IDF paths (kept so existing data files aren't orphaned) ───────
TFIDF_VECTORIZER_PATH = DATA_DIR / "tfidf_vectorizer.pkl"
TFIDF_MATRIX_PATH     = DATA_DIR / "tfidf_matrix.pkl"

# ── Ranking weights: final_score = ALPHA*sim + BETA*mktcap_norm + GAMMA*sector_match
# Semantic similarity (ALPHA) is intentionally the dominant signal.
# Market cap (BETA) is a tiebreaker, not a primary rank driver — this prevents
# Apple or Google from crowding out a smaller but more relevant company.
# Previous weights (0.60 / 0.25 / 0.15) over-penalised smaller caps like UBER.
ALPHA = 0.75   # was 0.60
BETA  = 0.15   # was 0.25
GAMMA = 0.10   # was 0.15

TOP_N_DEFAULT = 10

# Top 100 S&P 500 tickers by approximate market cap (as of early 2026)
TOP_100_SP500 = [
    "AAPL","NVDA","MSFT","AMZN","GOOGL","META","TSLA","AVGO","BRK-B","JPM",
    "LLY","V","UNH","XOM","MA","COST","HD","PG","WMT","NFLX",
    "JNJ","BAC","ABBV","CRM","ORCL","KO","MRK","CVX","CSCO","ADBE",
    "WFC","PEP","TMO","LIN","MCD","ACN","IBM","AMD","ABT","GE",
    "DIS","QCOM","TXN","ISRG","PM","DHR","RTX","NEE","GS","UBER",
    "NOW","HON","T","BKNG","INTC","VZ","SPGI","C","AMGN","CAT",
    "BLK","DE","INTU","COP","SBUX","PLD","BA","MS","MDLZ","MMC",
    "GILD","SYK","MO","REGN","ADI","PGR","PANW","KLAC","LRCX","CME",
    "CB","CI","EOG","ELV","ADP","FI","ANET","USB","DUK","SO",
    "ETN","ITW","ZTS","SLB","NOC","APH","MMM","WM","ECL","GOOG"
]
