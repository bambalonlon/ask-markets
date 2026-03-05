# Ask Markets — Production System Design
**Target:** Mid-to-large fintech or investment research platform
**Document version:** 1.0
**Scope:** Architecture, data pipelines, embedding infrastructure, RAG layer, and governance

---

## 1. Overview and Goals

The production version of Ask Markets is a **semantic equity search and research assistant** that lets analysts and portfolio managers find companies, themes, and signals using natural language. At production scale the core challenges are:

- **Data freshness**: market data, filings, and news change continuously; embeddings go stale
- **Retrieval quality**: a single embedding per document doesn't capture multi-faceted companies; dense retrieval alone misses structured signals (P/E, sector filters)
- **Answer grounding**: free-form Q&A answers must be traceable to specific data sources with citations, not hallucinated
- **Compliance and auditability**: every result, ranking decision, and generated answer must be logged and explainable to risk/compliance teams
- **Latency**: sub-300ms P95 for retrieval; sub-3s P95 for RAG answers

---

## 2. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        CLIENT LAYER                                  │
│   Web UI  │  VS Code / Copilot plugin  │  REST API  │  Bloomberg BLP │
└─────────────────────┬───────────────────────────────────────────────┘
                       │ HTTPS / WebSocket
┌──────────────────────▼──────────────────────────────────────────────┐
│                     API GATEWAY  (Kong / AWS API Gateway)            │
│   Auth (OAuth2/JWT) │ Rate limiting │ Request logging │ TLS          │
└──────┬──────────────┬──────────────────────────┬───────────────────┘
       │              │                          │
┌──────▼────┐  ┌──────▼──────────┐  ┌───────────▼────────────────────┐
│  Search   │  │   RAG Service   │  │    Admin / Ingest Control       │
│  Service  │  │  (LLM + grounding│  │  (corpus refresh, model swap,  │
│           │  │   + citations)  │  │   A/B config, eval dashboard)  │
└──────┬────┘  └──────┬──────────┘  └────────────────────────────────┘
       │              │
┌──────▼──────────────▼──────────────────────────────────────────────┐
│                   RETRIEVAL ENGINE                                   │
│   Dense retrieval (vector DB)  +  Structured filter (SQL/ES)        │
│   Cross-encoder reranking  +  Fundamentals booster                  │
└──────────────────────────────────────────────────────────────────────┘
        │                        │
┌───────▼──────────┐   ┌─────────▼───────────────────────────────────┐
│  Vector Store    │   │   Structured Store                           │
│  (Pinecone /     │   │   PostgreSQL + Elasticsearch                 │
│  Weaviate /      │   │   market_cap, P/E, sector, revenue,         │
│  pgvector)       │   │   earnings dates, analyst ratings            │
└──────────────────┘   └─────────────────────────────────────────────┘
        ▲                        ▲
┌───────┴────────────────────────┴────────────────────────────────────┐
│                  EMBEDDING & INGEST PIPELINE                         │
│   (Airflow / Prefect DAGs — runs continuously + on-demand)          │
└─────────────────────────────────────────────────────────────────────┘
        ▲
┌───────┴─────────────────────────────────────────────────────────────┐
│                   RAW DATA SOURCES                                   │
│  Market data │ SEC EDGAR │ News/NLP feeds │ Earnings transcripts    │
│  Analyst reports │ 8-K / 10-K / 10-Q filings │ ESG data            │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 3. Data Ingestion and Normalization

### 3a. Source hierarchy

| Tier | Source | Update cadence | Used for |
|------|--------|---------------|----------|
| 1 | Bloomberg / Refinitiv | Real-time tick + daily EOD | Prices, financials, corporate actions |
| 2 | SEC EDGAR XBRL API | On filing (~4× per year) | 10-K/10-Q text, structured financials |
| 3 | NewsAPI / Factset News | Continuous (5-min lag) | Earnings surprises, M&A, macro themes |
| 4 | Earnings call transcripts | Quarterly (post-market) | Forward guidance, management tone |
| 5 | Yahoo Finance / Alpha Vantage | Fallback daily | Descriptions, sector/industry tags |

### 3b. Normalization layer

All sources feed into a **canonical Instrument record** stored in PostgreSQL:

```
instruments
  ticker          TEXT PK
  name            TEXT
  isin            TEXT
  sector          TEXT         (GICS Level 1)
  industry        TEXT         (GICS Level 2)
  description     TEXT         (refreshed weekly)
  market_cap      BIGINT
  pe_ratio        FLOAT
  revenue_ttm     BIGINT
  ebitda_ttm      BIGINT
  analyst_rating  TEXT
  last_updated    TIMESTAMPTZ
  description_hash  TEXT       (SHA-256 — triggers re-embedding if changed)
```

A **data normalization service** (Python + Pydantic) validates and deduplicates records at ingest time. Vendor-specific fields are mapped to the canonical schema; conflicts are resolved by source priority.

### 3c. Change detection

Every ingested description is SHA-256 hashed. A **hash comparison job** (runs every 15 minutes) detects changes and enqueues only changed tickers for re-embedding, avoiding full-corpus rebuilds on every update. This reduces embedding compute by ~95% for a typical day.

---

## 4. Embedding Generation, Storage, and Rescoring

### 4a. Text pipeline

Each instrument produces **three text representations**, each embedded separately:

| Representation | Content | Used for |
|---------------|---------|----------|
| `doc_text` | Full description (Yahoo/EDGAR/Bloomberg) | Primary dense retrieval |
| `headline_text` | Latest 5 news headlines concatenated | Trend/event retrieval |
| `financials_text` | "Revenue $Xbn, P/E Y, sector Z, rating W" | Fundamental-aware queries |

Each representation is split into sentences (≥ 25 chars). Both document-level and sentence-level embeddings are stored, enabling **max-sim retrieval** (match against the single most relevant sentence rather than an averaged document vector).

### 4b. Embedding model selection

```
Production baseline: BAAI/bge-large-en-v1.5  (1024-dim, ~600 MB)
  — upgrade from bge-small; materially better cosine separation on financial queries

Reranking:          cross-encoder/ms-marco-MiniLM-L-12-v2
  — deeper than L-6; same latency envelope at batch-16

Future:             Fine-tune on proprietary query-click and analyst-query logs
  — quarterly fine-tune cycle using triplet loss on (query, relevant_doc, hard_neg)
```

Model versions are pinned in a **model registry** (MLflow). Promotion from staging to production requires passing the quality test suite (see Section 6).

### 4c. Vector store design

**Technology:** Pinecone (managed) or pgvector (self-hosted, lower cost for <10M vectors)

**Index structure:**

```
namespace: "doc_embeddings"     # one vector per instrument, 1024-dim
namespace: "sent_embeddings"    # one vector per sentence, tagged with ticker + position
namespace: "news_embeddings"    # one vector per news headline, tagged with ticker + date
```

Each vector carries metadata: `{ticker, doc_type, date, hash}` to support filtered retrieval (e.g., "find healthcare companies with news in the last 7 days").

**Upsert strategy:** Embedding pipeline calls `upsert(ticker_id, vector, metadata)`. Pinecone deduplicates by ID; old sentence vectors for a changed ticker are deleted before inserting new ones.

### 4d. Structured rescoring (hybrid retrieval)

Pure dense retrieval doesn't capture hard filters ("show me profitable mid-caps"). The retrieval engine combines:

1. **Dense retrieval** — vector DB ANN search, returns top-100 candidates with cosine scores
2. **Structured filter** — Elasticsearch (or PostgreSQL) post-filters by sector, market_cap range, P/E range, analyst rating, date range
3. **Cross-encoder reranking** — (query, passage) pair scorer over the remaining candidates
4. **Fundamentals boost** — weighted composite:
   ```
   final_score = 0.60 × ce_score + 0.25 × mktcap_norm + 0.15 × sector_match
   ```
5. **Market cap sort** — final display order is market cap descending within the returned set

The combination of dense + structured hybrid retrieval means a query like "profitable large-cap semiconductor companies" correctly narrows the candidate pool before the expensive cross-encoder step.

---

## 5. Retrieval-Augmented Generation (RAG) Layer

### 5a. Use cases

The RAG layer sits on top of retrieval and answers free-form questions like:

- *"Why did Nvidia's revenue accelerate in 2024 and will it continue?"*
- *"Compare the GLP-1 drug pipelines of Eli Lilly and Novo Nordisk."*
- *"What are the key risks for autonomous vehicle companies?"*

### 5b. RAG pipeline design

```
User query
    │
    ▼
[Query Rewriter]  — expand/clarify query for retrieval
    │              e.g., "weight loss drugs" → "GLP-1 obesity treatment semaglutide tirzepatide"
    ▼
[Retriever]       — returns top-10 instrument summaries + 3 relevant news items per company
    │
    ▼
[Context Builder] — assembles grounded context block:
    │               • instrument description (≤ 500 tokens each)
    │               • latest earnings summary (≤ 300 tokens each)
    │               • cited source: ticker, date, source name
    ▼
[LLM Generation]  — LLM (GPT-4o or Claude Sonnet) with strict system prompt:
    │               "Answer using ONLY the provided context.
    │                Cite every factual claim as [TICKER: source_type: date].
    │                If the context doesn't support a claim, say 'data not available'."
    ▼
[Citation Validator] — regex-parses citations, verifies each maps to a real
    │                  source in the context block; strips unsupported claims
    ▼
[Compliance Filter]  — blocks outputs containing investment advice, price targets,
    │                  buy/sell recommendations without proper disclaimers
    ▼
Grounded answer with inline citations + source list
```

### 5c. Grounding and hallucination reduction

The most effective anti-hallucination measures in financial RAG are:

**Context constraints:** The LLM system prompt explicitly forbids claims not in context. Claims are expected to carry citations. A post-generation parser checks every citation against the actual retrieved context; unanchored claims are flagged or removed.

**Retrieval quality gate:** A **retrieval confidence score** is computed before generation. If the top-1 cosine similarity is below 0.45 (no strong match exists), the system returns "insufficient data" rather than attempting generation on a weak context.

**Temperature and sampling:** For factual financial answers, temperature = 0.1 to 0.2. No creative augmentation.

**Source-typed context:** Each context chunk is labeled with its source type (`SEC_FILING`, `EARNINGS_CALL`, `NEWS`, `DESCRIPTION`). The LLM is prompted to prefer `SEC_FILING` and `EARNINGS_CALL` over `DESCRIPTION` for financial claims, increasing factual precision.

---

## 6. Governance, Quality, and Observability

### 6a. Hallucination reduction and compliance guardrails

| Layer | Mechanism |
|-------|-----------|
| Retrieval | Minimum similarity threshold (0.45) before generation; no answer if context is weak |
| Generation | Citation-required system prompt; post-generation citation validator |
| Output | Compliance filter for investment advice, MNPI-adjacent content, regulatory restrictions |
| Logging | Every generated answer stored with full prompt, context, and model version for audit |

Compliance filter rules are maintained as a YAML config file (`compliance_rules.yaml`) updated by the legal/compliance team without code changes. Example rules:

```yaml
block_patterns:
  - "buy now"
  - "price target of \$\d+"
  - "guaranteed return"
required_disclaimers:
  - if_contains: ["recommend", "advise", "suggest buying"]
    append: "This is not investment advice. Past performance does not guarantee future results."
```

### 6b. Retrieval quality: evaluation harness

A **golden query set** of ~200 labeled (query, expected_tickers) pairs is maintained and run against every model or ranking change. It includes the queries from Section 4 of this document ("autonomous cars", "weight loss drugs") and 200+ others across sectors.

The quality gate before any promotion:

```
metric                        threshold
──────────────────────────────────────
Recall@5 (expected in top 5)  ≥ 0.82
NDCG@10                       ≥ 0.74
P95 dense_score for known pairs ≥ 0.60
Zero regressions vs. baseline
```

Results are stored in a **quality dashboard** (Grafana + PostgreSQL) with per-query drill-down, so a regression on "GLP-1 drugs" is immediately traceable to the model or weight change that caused it.

### 6c. A/B testing for ranking changes

The retrieval engine supports a **traffic-split flag** per request, set by the API gateway:

```
GET /search?q=autonomous+cars
X-Experiment-Bucket: control | treatment_A
```

The search service reads the bucket from the request header and selects ranking weights (ALPHA, BETA, GAMMA) or reranker model version from the experiment config. Both variants' results and scores are logged to the experiment events table. After 1,000 queries per variant, the experiment dashboard computes:

- Click-through rate (CTR) on results (instrumented in the UI)
- Relevance score uplift (automatic, using the golden set)
- Latency difference between variants

Promotions require statistical significance (p < 0.05) and no latency regression.

### 6d. Latency budget and SLOs

| Operation | Target P50 | Target P95 | Notes |
|-----------|-----------|-----------|-------|
| Dense retrieval (top-100) | 15ms | 40ms | Pinecone / pgvector ANN |
| Structured filter (ES) | 10ms | 25ms | Co-located with retrieval |
| Cross-encoder reranking | 30ms | 80ms | GPU-backed; batch-16 |
| Fundamentals boost | < 1ms | < 2ms | Pure in-memory |
| Total search P95 | — | < 200ms | Full pipeline |
| RAG answer generation | — | < 3s | LLM via streaming; first token < 800ms |

**Latency controls:**
- Cross-encoder is the bottleneck; it runs on a dedicated GPU worker pool (T4 × 2, autoscaled)
- ANN search uses approximate algorithms (HNSW with ef=200); exact recall is traded for speed
- RAG responses stream token-by-token to the UI; perceived latency is first-token time, not full generation

### 6e. Observability stack

```
Logs:      Structured JSON → Datadog / CloudWatch (every query, retrieval, generation)
Metrics:   Prometheus → Grafana dashboards (latency percentiles, error rates, cache hit rate)
Traces:    OpenTelemetry spans through the full pipeline (gateway → retrieval → LLM)
Alerts:    PagerDuty for P95 > 500ms sustained 5 min; error rate > 1% sustained 2 min
Audit log: Immutable append-only store (S3 + Athena) for compliance; every answer logged
```

Key metrics tracked per deployment:

- `retrieval_p95_ms` — overall retrieval latency
- `embedding_staleness_hours` — max age of any embedding in the live index
- `hallucination_flag_rate` — % of answers where citation validator flagged an unsupported claim
- `golden_set_recall_at5` — nightly run of the golden query set against production

---

## 7. Infrastructure and Deployment

### 7a. Compute topology

```
┌─────────────────────────────────────────────────────────────────────┐
│  Kubernetes cluster (EKS / GKE)                                     │
│                                                                      │
│  search-service       (4× CPU pods, HPA on RPS)                     │
│  rag-service          (2× CPU pods + LLM API calls; streaming)       │
│  embedding-worker     (2× T4 GPU pods; batch upsert, reranking)     │
│  ingest-scheduler     (1× pod running Airflow or Prefect)           │
│  admin-service        (1× pod; experiment config, eval dashboard)   │
└─────────────────────────────────────────────────────────────────────┘

External managed services:
  Pinecone            — vector index (or self-hosted pgvector on RDS)
  RDS PostgreSQL      — canonical instrument store, audit log
  Elasticsearch       — structured filter + full-text fallback
  Redis               — query result cache (TTL 5 min), model output cache
  S3                  — raw data archive, model artifacts, audit log
  OpenAI / Anthropic  — LLM API for RAG generation
```

### 7b. Deployment process

1. **PR gate:** unit tests + golden set evaluation must pass (regression-free)
2. **Staging deploy:** full pipeline deployed to a staging environment; synthetic load test
3. **Shadow mode:** new model runs in parallel with production; outputs compared but not served
4. **Canary:** 5% traffic → 25% → 50% → 100%, with automated rollback if SLOs breach
5. **Post-deploy:** 24h watchdog on hallucination rate and golden set regression

---

## 8. From Prototype to Production: Key Gaps to Close

| Current (prototype) | Production requirement | Priority |
|--------------------|----------------------|---------|
| 100 hard-coded S&P 500 tickers | Dynamic universe from Bloomberg/EDGAR, 5,000–10,000 instruments | High |
| Nightly rebuild from Yahoo Finance | Change-detected incremental upsert, <15 min staleness | High |
| bge-small-en-v1.5 (384-dim) | bge-large-en-v1.5 (1024-dim) or fine-tuned domain model | Medium |
| Single document embedding | Sentence-level max-sim retrieval + news embeddings | Done (v0.4.1) |
| No hallucination controls | Citation-required RAG with compliance filter | High |
| Flat file corpus.json | PostgreSQL + Pinecone with audit trail | High |
| No A/B framework | Experiment bucket header + metrics pipeline | Medium |
| Manual golden set (2 queries) | 200+ golden queries, nightly CI evaluation | Medium |
| No auth | OAuth2/JWT, team-level access controls, audit log per user | High |

---

*Document maintained by the Ask Markets engineering team. Update when architecture changes, new data sources are added, or ranking logic is modified.*
