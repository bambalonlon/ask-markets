"""
Ask Markets – FastAPI Application
Version: 0.3.0
Endpoints: /query, /user/register, /user/switch, /user/me, /history, /users, /validate
Serves static UI at /
"""
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

from skills.logger import init_db, log_action, log_query, _log
from skills.user_management import register_user, switch_user, list_users, get_user_history, get_active_session
from skills.search_retrieval import search, invalidate_cache
from skills.sec_validator import validate_ticker, validate_tickers_batch
from skills.data_ingestion import load_corpus
from config import TOP_N_DEFAULT, BASE_DIR


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    _log.info("Ask Markets API started")
    yield
    _log.info("Ask Markets API shutting down")


app = FastAPI(title="Ask Markets", version="0.3.0", lifespan=lifespan)

STATIC_DIR = BASE_DIR / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ── Pydantic models ────────────────────────────────────────────────────────────
class UserIn(BaseModel):
    name: str
    email: str

class SwitchIn(BaseModel):
    email: str

class QueryIn(BaseModel):
    query: str
    top_n: Optional[int] = TOP_N_DEFAULT
    user_id: Optional[int] = None
    session_id: Optional[int] = None

class ValidateIn(BaseModel):
    query: str
    tickers: list[str]          # List of ticker symbols to validate (e.g. ["AAPL", "NVDA"])
    user_id: Optional[int] = None


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = STATIC_DIR / "index.html"
    return FileResponse(str(html_path))


@app.post("/user/register")
async def api_register(body: UserIn):
    try:
        result = register_user(body.name, body.email)
        return {"status": "ok", "user": result}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/user/switch")
async def api_switch(body: SwitchIn):
    try:
        result = switch_user(body.email)
        return {"status": "ok", "user": result}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/users")
async def api_list_users():
    return {"users": list_users()}


@app.get("/history/{user_id}")
async def api_history(user_id: int, limit: int = 50):
    return {"history": get_user_history(user_id, limit)}


@app.post("/query")
async def api_query(body: QueryIn):
    if not body.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    t0 = time.perf_counter()
    try:
        result = search(body.query, body.top_n or TOP_N_DEFAULT)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    latency_ms = int((time.perf_counter() - t0) * 1000)

    session_id = None
    if body.user_id:
        session_id = body.session_id or get_active_session(body.user_id)

    log_query(
        user_id=body.user_id,
        session_id=session_id,
        query_text=body.query,
        query_type=result["query_type"],
        top_n=body.top_n or TOP_N_DEFAULT,
        results=[r["ticker"] for r in result["results"]],
        latency_ms=latency_ms,
    )

    return {
        "status": "ok",
        "query": body.query,
        "query_type": result["query_type"],
        "latency_ms": latency_ms,
        "count": result["count"],
        "results": result["results"],
    }


@app.post("/validate")
async def api_validate(body: ValidateIn):
    """
    SK-09: Validate search results against SEC 10-K Item 1 'Business' descriptions.

    For each ticker in body.tickers, fetches the latest 10-K from SEC EDGAR,
    extracts the Item 1 Business section, and computes TF-IDF cosine similarity
    against the user's original query and the corpus description for that ticker.

    Confidence thresholds (query_vs_sec cosine similarity):
      HIGH   >= 0.35  ✅
      MEDIUM >= 0.15  ⚠️
      LOW    <  0.15  ❌
    """
    if not body.tickers:
        raise HTTPException(status_code=400, detail="No tickers provided for validation")
    if len(body.tickers) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 tickers per validation request")

    # Load corpus to get stored descriptions for each ticker
    try:
        corpus = load_corpus()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Corpus not built. Run build_corpus.py first.")

    corpus_map = {inst["ticker"]: inst.get("description", "") for inst in corpus}

    items_to_validate = [
        {"ticker": t.upper(), "description": corpus_map.get(t.upper(), "")}
        for t in body.tickers
    ]

    results = validate_tickers_batch(
        tickers_with_descriptions=items_to_validate,
        query=body.query,
        user_id=body.user_id,
    )

    return {
        "status": "ok",
        "query": body.query,
        "validated": len(results),
        "thresholds": {"HIGH": 0.35, "MEDIUM": 0.15},
        "results": results,
    }


# Module-level corpus cache for fast per-ticker lookups
_corpus_index: dict = {}

@app.get("/corpus/{ticker}")
async def api_corpus_ticker(ticker: str):
    """Return the stored corpus record for a single ticker (name, sector, description, source…)."""
    global _corpus_index
    if not _corpus_index:
        try:
            corpus = load_corpus()
            _corpus_index = {inst["ticker"]: inst for inst in corpus}
        except FileNotFoundError:
            raise HTTPException(
                status_code=503,
                detail="Corpus not built. Run build_corpus.py first.",
            )
    t = ticker.upper()
    if t not in _corpus_index:
        raise HTTPException(status_code=404, detail=f"{t} not found in corpus")
    return {"status": "ok", "instrument": _corpus_index[t]}


@app.get("/db", response_class=HTMLResponse)
async def db_viewer():
    """Serve the built-in SQLite database viewer UI."""
    html_path = STATIC_DIR / "db.html"
    return FileResponse(str(html_path))


@app.get("/db/data")
async def db_data(table: str = "query_log", limit: int = 200):
    """
    Return rows from any of the four app tables as JSON.
    Used by the /db viewer page to render data without SQL.

    Tables: query_log, action_log, users, sessions
    """
    ALLOWED = {"query_log", "action_log", "users", "sessions"}
    if table not in ALLOWED:
        raise HTTPException(status_code=400, detail=f"Unknown table '{table}'. Allowed: {sorted(ALLOWED)}")

    import sqlite3 as _sqlite3
    from config import DB_PATH as _DB_PATH

    conn = _sqlite3.connect(str(_DB_PATH))
    conn.row_factory = _sqlite3.Row
    try:
        cur = conn.execute(
            f"SELECT * FROM {table} ORDER BY id DESC LIMIT ?", (limit,)
        )
        rows = [dict(r) for r in cur.fetchall()]
        # Get total row count
        total = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()

    return {"table": table, "count": len(rows), "total": total, "rows": rows}


@app.get("/db/tables")
async def db_tables():
    """Return row counts for all four tables — used by the DB viewer summary bar."""
    import sqlite3 as _sqlite3
    from config import DB_PATH as _DB_PATH

    conn = _sqlite3.connect(str(_DB_PATH))
    conn.row_factory = _sqlite3.Row
    try:
        tables = ["query_log", "action_log", "users", "sessions"]
        counts = {}
        for t in tables:
            try:
                counts[t] = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            except Exception:
                counts[t] = 0
    finally:
        conn.close()
    return {"counts": counts}


@app.get("/health")
async def health():
    from skills.embedding_builder import index_ready
    from config import CORPUS_PATH
    return {
        "status": "ok",
        "corpus_ready": CORPUS_PATH.exists(),
        "index_ready": index_ready(),
    }
