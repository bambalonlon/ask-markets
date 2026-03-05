# Ask Markets — System Specification
**Version:** 0.7.0
**Last Updated:** 2026-03-05
**Author:** Ofer Harari
**Status:** Active Development — dense semantic search upgrade

---

## Table of Contents
1. [Overview](#overview)
2. [Goals & Constraints](#goals--constraints)
3. [System Architecture](#system-architecture)
4. [Skills Breakdown](#skills-breakdown)
5. [Data Sources & Ingestion](#data-sources--ingestion)
6. [Embedding & Search Layer](#embedding--search-layer)
7. [SEC 10-K Validation Layer (SK-09)](#sec-10-k-validation-layer-sk-09)
8. [User Management & Sessions](#user-management--sessions)
9. [Logging & Audit Trail](#logging--audit-trail)
10. [Web UI](#web-ui)
11. [Testing Strategy](#testing-strategy)
12. [Production System Design](#production-system-design)
12. [Open Decisions](#open-decisions)
13. [Changelog](#changelog)

---

## Overview

**Ask Markets** is a natural-language equity instrument search engine. Given a free-text query (e.g., *"US large-cap semiconductor stocks with strong growth"*) or a raw ticker, the system retrieves the most relevant instruments from a curated universe of the **top 100 S&P 500 tickers**, ranked by textual similarity and fundamental relevance boosting.

The system is designed as a modular, skill-based service where each component (data ingestion, embedding, search, UI, logging) is independently editable and testable.

---

## Goals & Constraints

| Goal | Details |
|------|---------|
| **Corpus** | Top 100 S&P 500 tickers (by market cap) |
| **Input modes** | Raw ticker lookup OR natural-language query |
| **Similarity methods** | TF-IDF + cosine similarity; optional word embedding upgrade |
| **UI** | Local web app (localhost) with simple query box |
| **User management** | Name + email registration; session switching; per-user activity log |
| **Persistence** | Local database for requests, users, embeddings |
| **Observability** | Full action logs for every request, skill call, and DB operation |
| **Versioning** | Spec and code versioned; changelog maintained |
| **Tests** | Unit tests per skill; integration test for full query flow |
| **Language** | TBD — Python preferred for NLP ecosystem |

---

## System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        Web UI (localhost)                     │
│              Simple HTML form + results table                 │
└───────────────────────────┬──────────────────────────────────┘
                            │ HTTP
┌───────────────────────────▼──────────────────────────────────┐
│                     API Server (Flask / FastAPI)              │
│  /query  /validate  /corpus/{ticker}  /user/register         │
│  /user/switch  /users  /history/{id}  /health                │
└────┬──────────────┬──────────────────────┬───────────────────┘
     │              │                      │
     ▼              ▼                      ▼
┌─────────┐  ┌────────────┐       ┌───────────────┐
│  Search  │  │   User     │       │  Logger /     │
│  Engine  │  │ Management │       │  Audit Trail  │
│  Skill   │  │   Skill    │       │   Skill       │
└────┬─────┘  └─────┬──────┘       └───────┬───────┘
     │              │                      │
     ▼              ▼                      ▼
┌──────────────────────────────────────────────────────────────┐
│                    Local SQLite Database                      │
│  tables: users | sessions | queries | results | instruments  │
└──────────────────────────────────────────────────────────────┘
     ▲
     │
┌────┴────────────────────────────────────────────────────────┐
│                  Instrument Corpus (offline)                  │
│   Skill: Data Ingestion — top 100 S&P tickers               │
│   Skill: Embedding Build — TF-IDF matrix + metadata store    │
└─────────────────────────────────────────────────────────────┘
```

---

## Skills Breakdown

Each skill is a self-contained Python module with its own unit test file. Skills communicate via well-defined interfaces (input/output schemas). Changing one skill should not require changes to other skills.

| Skill ID | Name | Responsibility | File |
|----------|------|----------------|------|
| `SK-01` | **Data Ingestion** | Fetch top 100 S&P 500 tickers + company descriptions. Primary: yfinance. Fallback: Seeking Alpha API then page HTML. Retry with exponential backoff on 429s. | `skills/data_ingestion.py` |
| `SK-02` | **Embedding Builder** | Build and persist dense embeddings (BGE-small-en-v1.5, 384-dim) + per-sentence embeddings for semantic phrase matching | `skills/embedding_builder.py` |
| `SK-03` | **Search & Retrieval** | Dense retrieval → cross-encoder reranking → fundamentals boost → semantic phrase matching per result | `skills/search_retrieval.py` |
| `SK-04` | **Fundamentals Booster** | Apply numeric fundamentals (market cap, P/E, sector) as relevance multipliers | `skills/fundamentals_booster.py` |
| `SK-05` | **User Management** | Register user (name + email), switch user, track active session | `skills/user_management.py` |
| `SK-06` | **Logger / Audit** | Log every action (query, result, user switch, error) to DB with timestamp | `skills/logger.py` |
| `SK-07` | **API Server** | Expose HTTP endpoints; wire all skills together | `main.py` |
| `SK-08` | **Web UI** | Serve static HTML/JS frontend; result rendering | `static/index.html` |
| `SK-09` | **SEC 10-K Validator** | Validate matched tickers against SEC EDGAR 10-K Item 1 "Business" via TF-IDF | `skills/sec_validator.py` |

---

## Data Sources & Ingestion (SK-01)

### Universe Definition
- **Top 100 S&P 500 tickers by market cap** — hardcoded in `config.py` (`TOP_100_SP500`).

### Company Description — Source Priority Chain

SK-01 v0.4.0 implements a tiered fallback so the corpus build completes even when Yahoo Finance rate-limits requests:

| Priority | Source | Method | Fields available |
|----------|--------|--------|-----------------|
| **1 (primary)** | **yfinance** | `yf.Ticker(t).info` | Full: name, sector, industry, market_cap, pe_ratio, description, country |
| **2 (fallback)** | **Seeking Alpha API** | `GET /api/v3/symbols/{t}/profile` (JSON) | description only |
| **3 (fallback)** | **Seeking Alpha page** | Scrape `__NEXT_DATA__` JSON embedded in page HTML | description only |
| **4 (skip)** | — | All sources failed | Ticker excluded from corpus; build continues |

Each instrument record includes a `"source"` field (`"yfinance"` or `"seekingalpha"`) visible in the company profile modal.

### Rate-Limit Handling (yfinance)
- Yahoo Finance rate-limits the crumb-fetch step; yfinance ≤ 0.2.43 uses the error message as the crumb token, poisoning every subsequent request.
- **Fix:** upgraded to `yfinance>=0.2.50` (correct crumb handling) + up to 4 retries with exponential backoff (10 s → 20 s → 40 s, plus ±0.5 s jitter). A 3-second warm-up pause before the first ticker allows the session to establish cleanly.
- Base inter-request delay: **1.5 s ± 0.5 s jitter** (was 0.3 s).

### Python 3.13 Compatibility
`pandas==2.2.2` and `numpy==1.26.4` predate Python 3.13 and have no pre-built wheels for it. `requirements.txt` updated to:
- `pandas>=2.2.3`, `numpy>=2.0.0`, `scikit-learn>=1.6.0`

### Data Stored Per Instrument
```json
{
  "ticker": "AAPL",
  "name": "Apple Inc.",
  "sector": "Technology",
  "industry": "Consumer Electronics",
  "market_cap": 2800000000000,
  "pe_ratio": 29.5,
  "description": "Apple Inc. designs, manufactures, and markets ...",
  "country": "US",
  "source": "yfinance"
}
```

---

## SEC 10-K Validation Layer (SK-09)

### Purpose
After a user receives search results, they can trigger on-demand validation of any matched ticker against its SEC EDGAR 10-K filing. This provides an independent grounding signal: if the SEC's own description of the company matches the user's query, it confirms the match quality.

### Data Source — Filing Type Resolution (auto-detected)

| Filer type | Filing form | Section extracted | Section name |
|------------|-------------|-------------------|--------------|
| US domestic filer | **10-K** (preferred) | Item 1 | "Business" |
| Foreign private issuer | **20-F** (fallback) | Item 4 | "Information on the Company" |

The system tries 10-K first for every ticker. If none is found (foreign private issuer), it automatically falls back to 20-F. The `form_type` field in validation results tells the UI which path was taken.

- **Why not 10-Q?** The 10-Q contains quarterly financials + MD&A (performance discussion), not the core business description. 10-K Item 1 / 20-F Item 4 are the semantic equivalents of the yfinance `longBusinessSummary` used in our corpus.
- **Source:** SEC EDGAR public API — fully free, no auth required
  - CIK resolution: `https://www.sec.gov/files/company_tickers.json`
  - Filing index: `https://data.sec.gov/submissions/CIK{cik10}.json`
  - Document download: `https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{primary_doc}`

### Validation Flow
```
User clicks [Validate with SEC 📊] for selected tickers
    │
    ▼
POST /validate  {query, tickers: ["AAPL","NVDA"], user_id}
    │
    ▼
For each ticker:
  1. Resolve ticker → CIK (SEC EDGAR company_tickers.json, cached)
  2. Find latest 10-K (submissions API)
  3. Download primary 10-K document (HTML)
  4. Extract Item 1 "Business" section via regex (capped at 8,000 chars)
  5. Build TF-IDF over [query, corpus_description, sec_text]
  6. Compute cosine similarity:
       query_vs_sec   = sim(query, sec_text)
       corpus_vs_sec  = sim(corpus_desc, sec_text)
  7. Apply threshold → confidence label + badge
    │
    ▼
Return validation results with badges displayed in UI
```

### Confidence Thresholds (TF-IDF cosine similarity, conservative scale)
| Score Range | Label | Badge | Interpretation |
|-------------|-------|-------|----------------|
| ≥ 0.35 | HIGH | ✅ | Strong confirmation — SEC description aligns with query |
| 0.15 – 0.34 | MEDIUM | ⚠️ | Plausible match — some semantic overlap |
| < 0.15 | LOW | ❌ | Weak — query domain likely differs from this company's core business |

### Two Scores Explained
- **`query_vs_sec`** (primary): Direct comparison — how well does the user's query describe what this company *officially* says it does?
- **`corpus_vs_sec`** (secondary): How well does our yfinance description align with the SEC filing? A low corpus_vs_sec score with high query_vs_sec indicates a data quality issue in our corpus.

### API Endpoint
```
POST /validate
Body: { "query": str, "tickers": [str, ...], "user_id": int | null }
Max tickers per request: 10
Returns: { status, query, validated, thresholds, results: [...] }
```

### UI Trigger
On-demand button "Validate with SEC 📊" appears in the results table after a search. User selects which tickers to validate. Latency: ~5–15 seconds per ticker (network + EDGAR fetch).

---

## Embedding & Search Layer (SK-02 + SK-03)

### Embedding Strategy

**Layer 1: Dense Semantic Embeddings (SK-02 v0.4.0)**
- Model: `BAAI/bge-small-en-v1.5` — 384-dimensional, fully local, no API key
- Runs via `sentence-transformers` library
- During build: encodes all 100 instrument descriptions (name + sector + industry + description), saves as `dense_embeddings.npy` (N × 384)
- Also pre-computes per-sentence embeddings stored in `dense_meta.json` for semantic phrase matching at query time
- BGE retrieval prefix (`"Represent this sentence for searching relevant passages: …"`) applied to queries for optimal asymmetric retrieval quality

**Layer 2: Cross-Encoder Re-ranking (SK-03 v0.5.0)**
- Model: `cross-encoder/ms-marco-MiniLM-L-6-v2` — ~90 MB, fully local
- Top-20 dense candidates passed through the cross-encoder as (query, passage) pairs
- Raw logits min-max scaled to [0.05, 0.95] for ordering only — `dense_score` (BGE cosine sim, true 0–1) is used by the relevance gate and fundamentals booster

### Search Flow (SK-03 v0.5.0)
```
User Query
    │
    ▼ Step 0: Query Expansion
  Short queries (≤3 tokens) expanded with domain synonyms
  e.g. "food delivery" → "online food delivery restaurant delivery app meal delivery service…"
  Expansion used only for the embedding step; original query shown to user
    │
    ▼ Step 1: Dense Retrieval (max-sim)
  BGE encodes expanded query → cosine sim vs all 100 instruments
  Score each company by its BEST matching sentence (not avg doc embedding)
  → fixes multi-topic dilution (e.g. GOOGL's Waymo vs Search vs YouTube)
    │
    ▼ Step 2: Cross-Encoder Rerank
  Top-20 candidates scored as (original_query, passage) pairs
  Min-max normalised; used for ordering only
    │
    ▼ Step 3: Dynamic Relevance Gate
  effective_gate = max(SIM_RELEVANCE_GATE=0.35, top_sim − TOP_K_GAP=0.10)
  If dense_score < effective_gate → final_score = 0.0 ("Semantically irrelevant")
  Gate rises automatically for short queries where scores cluster tightly
    │
    ▼ Step 4: Fundamentals Boost (SK-04)
  final_score = 0.75×sim + 0.15×mktcap_norm + 0.10×sector_match
  Semantic similarity is the dominant signal; market cap is a tiebreaker
    │
    ▼ Step 5: Tiered Sort
  Relevant tier (final > 0): sorted by final_score desc
  Gated tier (final = 0): sorted by market_cap desc
    │
    ▼ Step 6: Semantic Phrase Matching
  For each result: cosine_sim(query_vec, sentence_embeds[ticker])
  → sentences with sim ≥ 0.25, up to 3 per result
  → query keywords highlighted in the UI
```

### Ranking / Boost Formula (SK-04 v0.4.0)
```
final_score = α × similarity_score + β × normalized_market_cap + γ × sector_match
```
Current weights: **α=0.75** (semantic), **β=0.15** (market cap), **γ=0.10** (sector match)

Semantic similarity intentionally dominates — a smaller but genuinely relevant company (e.g. UBER for "food delivery") ranks above a trillion-dollar conglomerate with only tangential relevance.

Relevance gate: if `dense_score < effective_gate`, `final_score` is forced to 0.0 regardless of market cap or sector. The effective gate is dynamic: it rises above the static floor (0.35) when the top similarity score is high, automatically pruning off-topic large-caps for short queries.

---

## User Management & Sessions (SK-05)

### User Model
```sql
CREATE TABLE users (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  name        TEXT NOT NULL,
  email       TEXT UNIQUE NOT NULL,
  created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

### Session Model
```sql
CREATE TABLE sessions (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id    INTEGER REFERENCES users(id),
  started_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  ended_at   DATETIME
);
```

### Flows
- **Register:** POST `/user/register` → `{name, email}` → create user if not exists → open session
- **Switch user:** POST `/user/switch` → `{email}` → close current session → open new session
- **Current user:** GET `/user/me` → returns active session user

---

## Logging & Audit Trail (SK-06)

```sql
CREATE TABLE query_log (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id       INTEGER REFERENCES users(id),
  session_id    INTEGER REFERENCES sessions(id),
  query_text    TEXT,
  query_type    TEXT,  -- 'ticker' | 'natural_language'
  top_n         INTEGER,
  results_json  TEXT,  -- JSON array of returned tickers + scores
  latency_ms    INTEGER,
  timestamp     DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE action_log (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id    INTEGER,
  action     TEXT,   -- e.g. 'search', 'register', 'switch_user', 'fetch_data'
  detail     TEXT,
  status     TEXT,   -- 'success' | 'error'
  timestamp  DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

Every skill call emits a log entry. Log level (INFO/WARN/ERROR) written to file + DB.

---

## Web UI (SK-08)

### Layout
Single-page app at `/`. Fixed navbar at top, fixed ticker universe strip beneath it, two-column layout (sidebar + main content).

### Components

**Ticker Universe Strip** — fixed bar below the navbar showing all 100 tickers as scrollable pills. Clicking any pill opens the Company Profile Modal for that ticker.

**Company Profile Modal** — Bootstrap modal showing the full corpus record for a ticker:
- Header: ticker + company name, sector / industry / country
- Badges: source (green = yfinance, yellow = seekingalpha), market cap, P/E
- Full company description labelled *"used in TF-IDF index"* — the exact text fed into the embeddings, for debugging match quality
- Footer: "Search this ticker" button (closes modal, drops ticker into search box)

**Corpus API endpoint** — `GET /corpus/{ticker}` returns the stored corpus record for a single ticker. Module-level cache (`_corpus_index`) avoids re-reading disk on every click.

**Search Results Table** — columns: Ticker | Company | Sector | Market Cap | P/E | Similarity | **Semantic Match** | Final Score | Justification

**Semantic Match column** — shows up to 3 sentence excerpts from the company description whose embedding is closest to the query embedding (cosine similarity ≥ 0.40). These are description passages that mean the same thing as the query even if they use different words — the key debugging tool for understanding why a result was returned. Rendered as italic block-quote style entries. Shows "—" when no passage clears the threshold.

**Query History** — per-user, shows last 10 queries, auto-refreshes after each search.

---

## Testing Strategy

### Unit Tests (per skill)
| Test File | Tests |
|-----------|-------|
| `tests/test_data_ingestion.py` | Ticker fetch, description parse, data schema validation |
| `tests/test_embedding_builder.py` | TF-IDF fit, vector shape, similarity range [0–1] |
| `tests/test_search_retrieval.py` | Known query → expected ticker in top-3, edge cases |
| `tests/test_fundamentals_booster.py` | Score formula, weight normalization |
| `tests/test_user_management.py` | Register, duplicate email, switch user |
| `tests/test_logger.py` | Log entry creation, DB write, log file append |
| `tests/test_api_server.py` | HTTP endpoint smoke tests (200 status, JSON schema) |

### Integration Test
- End-to-end: register user → submit NL query → verify result schema → check log entry created

### Pre-release Gate
All unit tests must pass before any code change is considered released. Tests run via: `pytest tests/ -v`

---

## Production System Design

*(Full write-up for the interview system design portion)*

### (a) Data Ingestion & Normalization
- **Sources:** Bloomberg/Refinitiv for fundamentals; SEC EDGAR for filings; news feeds (Reuters, AP) via webhooks; internal research feeds
- **Pipeline:** Kafka-based event stream → normalization microservice (schema validation, dedup, currency normalization) → enrichment (NLP tagging, entity resolution) → sink to data lake (S3/GCS) + operational DB (PostgreSQL)
- **Cadence:** Real-time price/news, daily fundamentals refresh, quarterly filing ingestion

### (b) Embeddings & Metadata Storage
- **Text pipeline:** cleaning → chunking (description + latest news paragraphs) → embedding via hosted model (OpenAI `text-embedding-3-large` or self-hosted `e5-large`)
- **Vector index:** FAISS (single-node) → Pinecone / Weaviate (distributed, production)
- **Metadata:** PostgreSQL with JSONB columns for fundamentals; Elasticsearch for full-text + filter hybrid search
- **Rescoring:** Two-stage retrieval — ANN (approximate nearest neighbor) → candidate set of 100 → precision rerank with cross-encoder model (heavier, more accurate)

### (c) Retrieval-Augmented Generation (RAG)
- Query → retrieve top-K instrument documents (descriptions + recent news + fundamentals)
- Assemble context window: retrieved docs + structured data summary
- Pass to LLM (GPT-4o / Claude Sonnet) with system prompt: *"Answer only using the provided market data. Do not speculate beyond the data."*
- Stream response back with inline citations to source documents

### (d) Governance, Quality & Observability
- **Hallucination reduction:** strict grounding prompt; factual claim extraction + verification against retrieved data; confidence threshold — if similarity < 0.4, return "no match" rather than hallucinate
- **Compliance guardrails:** no investment advice framing (legal review of prompt templates); PII redaction in logs; audit trail for all user queries (regulatory requirement)
- **A/B testing:** ranking weight variants (α, β, γ) tested via shadow traffic; CTR and dwell-time as proxy metrics for relevance quality
- **Latency / SLO:** P95 < 500ms for retrieval; P95 < 3s for RAG full answer; embedding updates async (no user-facing latency); circuit breaker on external data providers

---

## Resolved Decisions

| # | Question | **Decision** |
|---|----------|-------------|
| 1 | **Data source for company descriptions** | ✅ `yfinance` primary; Seeking Alpha API + page HTML as automatic fallback |
| 2 | **Embedding approach** | ✅ Dense semantic search: BGE-small-en-v1.5 (384-dim) + cross-encoder reranking (ms-marco-MiniLM-L-6-v2), fully local |
| 3 | **Web UI framework** | ✅ Pure HTML + inline JS, served by FastAPI static mount |
| 4 | **API framework** | ✅ FastAPI (async, auto-docs at `/docs`) |
| 5 | **Local DB** | ✅ SQLite (stdlib `sqlite3`) |
| 6 | **Corpus refresh** | ✅ One-time build on first run via `build_corpus.py` script |

---

## Changelog

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 0.1.0 | 2026-03-04 | Ofer Harari | Initial spec draft |
| 0.2.0 | 2026-03-04 | Ofer Harari | Design decisions finalized: yfinance, TF-IDF, FastAPI, SQLite, HTML/JS UI, one-time corpus build |
| 0.3.0 | 2026-03-04 | Ofer Harari | Full implementation complete. All 8 skills implemented. 35/35 unit + integration tests passing. Project at ask_markets/ |
| 0.4.0 | 2026-03-04 | Ofer Harari | SK-09 SEC 10-K Validator added. POST /validate endpoint. 58/58 tests passing. Project directory moved to C:\Users\ofery\OneDrive\Ofer\claude-prototypes\Claude CoWork\Ask Market |
| 0.5.0 | 2026-03-04 | Ofer Harari | SK-09 extended: 20-F fallback for foreign private issuers. `form_type` field in validation results. `get_latest_annual_filing` replaces `get_latest_10k_info` (alias kept). 70/70 tests passing. |
| 0.6.0 | 2026-03-05 | Ofer Harari | SK-01: Seeking Alpha fallback (API + page scrape), exponential-backoff retry on 429s, `source` field in corpus records, `yfinance>=0.2.50`. Python 3.13 wheel fix (pandas/numpy/scikit-learn pinned to >= versions). SK-03: `matching_terms[]` per result (TF-IDF overlap terms, sorted by weight). SK-07: `GET /corpus/{ticker}` endpoint with module-level cache. SK-08: ticker universe strip, company profile modal, matching terms column in results table. `.gitignore` added for GitHub export. |
| 0.7.0 | 2026-03-05 | Ofer Harari | SK-02: Replaced TF-IDF with dense semantic embeddings (BAAI/bge-small-en-v1.5, 384-dim). Pre-computes sentence-level embeddings for semantic phrase matching. Outputs `dense_embeddings.npy` + `dense_meta.json`. SK-03: Cross-encoder reranking (ms-marco-MiniLM-L-6-v2) over top-20 dense candidates; sigmoid-normalised scores feed SK-04. Semantic phrase matching replaces keyword matching terms — shows description sentences semantically closest to query. SK-08: "Matching Terms" column renamed "Semantic Match", styled as italic block-quotes. `requirements.txt` adds `sentence-transformers>=3.0.0`, `torch>=2.0.0`. Tests fully rewritten with mock models (no download required). |
| 0.8.0 | 2026-03-05 | Ofer Harari | BGE query prefix corrected to retrieval-specific instruction. Max-sim retrieval scores each company by its best-matching sentence (fixes multi-topic dilution). CE normalization: sigmoid replaced with min-max scaling [0.05, 0.95]. Relevance gate added (sim < 0.35 → final_score = 0.0). Tiered market-cap sort keeps relevant results above gated ones. Ticker Lookup card in sidebar. Query word highlighting in Semantic Match column. Gated rows shown at 45% opacity. 27/27 tests passing. |
| 0.9.0 | 2026-03-05 | Ofer Harari | Four search quality improvements: (1) Sort relevant tier by final_score not market_cap — UBER ranks #1 for "food delivery". (2) Query expansion for short queries (≤3 tokens) — 18 curated expansions + template fallback improves BGE discrimination. (3) Dynamic relevance gate = max(0.35, top_sim − 0.10) — automatically prunes off-topic large-caps for short queries. (4) Reduced market-cap weight β 0.25→0.15, raised semantic weight α 0.60→0.75. Built-in DB viewer at `/db` — browse query_log, action_log, users, sessions without SQL. "🗄 View DB →" link added to sidebar. 80/80 tests passing. |
