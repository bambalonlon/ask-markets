"""
SK-03: Search & Retrieval
Version: 0.5.0

Dense semantic search pipeline:
  1. Expand short queries (≤3 tokens) for richer embedding signal
  2. Encode query with BGE-small (encode_query, retrieval-specific prefix)
  3. Max-sim retrieval: score each company by its BEST matching sentence,
     not its averaged document embedding → fixes multi-topic company dilution
  4. Cross-encoder reranking (ms-marco-MiniLM-L-6-v2) over candidates
  5. Dynamic relevance gate: gate = max(SIM_RELEVANCE_GATE, top_sim - TOP_K_GAP)
  6. Fundamentals boost (SK-04) with dynamic gate
  7. Sort: relevant tier by final_score desc, gated tier by market_cap desc
  8. Semantic phrase matching — pre-computed sentence embeddings reveal
     which description passages are semantically closest to the query

Change log:
  0.5.0 - Four quality improvements for short/ambiguous queries:
          Fix 1: Sort relevant tier by final_score (not raw market_cap).
                 UBER now ranks #1 for "food delivery" instead of #9.
          Fix 2: Query expansion for short queries (≤3 tokens).
                 "food delivery" → "online food delivery restaurant delivery app…"
                 Dramatically improves BGE cosine discrimination on short phrases.
          Fix 3: Dynamic relevance gate = max(SIM_RELEVANCE_GATE, top_sim−GAP).
                 For "food delivery" with top_sim=0.67 and GAP=0.10, gate rises
                 to 0.57, pruning off-topic large-caps automatically.
          Fix 4: Reduced BETA (market_cap weight) 0.25→0.15; ALPHA 0.60→0.75.
                 Semantic similarity now dominates over market_cap in final_score.
  0.4.2 - Fixed CE score normalization: replaced sigmoid with min-max scaling.
  0.4.1 - Max-sim retrieval: score by best sentence, not averaged doc embedding.
  0.4.0 - Replaced TF-IDF with dense retrieval + cross-encoder reranking.
  0.3.0 - TF-IDF with matching_terms vocabulary overlap.
  0.2.0 - Initial TF-IDF implementation.
"""
import re
import numpy as np

from skills.embedding_builder import (
    load_dense_index,
    encode_query,
    dense_index_ready,
    _get_embed_model,
)
from skills.data_ingestion import load_corpus
from skills.fundamentals_booster import boost_scores
from skills.logger import log_action, _log
from config import (
    TOP_N_DEFAULT,
    CROSS_ENCODER_MODEL_NAME,
    CROSS_ENCODER_CANDIDATES,
    SEMANTIC_MATCH_THRESHOLD,
    SEMANTIC_MATCH_MAX,
    SIM_RELEVANCE_GATE,
    TOP_K_GAP,
)

# ── Query expansion dictionary ─────────────────────────────────────────────────
# Short queries (≤3 tokens) embed into a broad semantic region in BGE-space.
# Expanding them with domain synonyms shifts the vector to a more specific area,
# dramatically improving cosine discrimination against description sentences.
#
# Format: lowercase normalized query → expanded phrase used for embedding only.
# The original query is kept for CE reranking and for all logging/UI display.
_QUERY_EXPANSIONS: dict[str, str] = {
    "food delivery":       "online food delivery restaurant delivery app meal delivery service food ordering platform",
    "autonomous cars":     "autonomous vehicles self-driving car technology robotaxi AV driverless",
    "weight loss drugs":   "obesity GLP-1 agonist weight loss pharmaceutical drug treatment semaglutide",
    "ai chips":            "artificial intelligence GPU neural network semiconductor accelerator chips inference",
    "cloud computing":     "cloud infrastructure SaaS software platform data center hosted services",
    "electric vehicles":   "electric vehicle EV battery automotive zero emission car charging infrastructure",
    "streaming":           "video streaming subscription entertainment content platform on-demand",
    "social media":        "social network platform user generated content advertising engagement feed",
    "cybersecurity":       "network security endpoint protection cybersecurity software threat detection firewall",
    "renewable energy":    "solar wind clean renewable energy power generation sustainability green",
    "ecommerce":           "online retail e-commerce marketplace shopping platform digital commerce",
    "semiconductors":      "semiconductor chip fabrication wafer integrated circuit fab design",
    "video games":         "video game gaming console interactive entertainment software publisher",
    "search engine":       "internet search engine web query advertising digital information retrieval",
    "ride sharing":        "ride hailing rideshare transportation mobility platform car service",
    "payments":            "digital payment processing fintech transaction network merchant acquiring",
    "drug discovery":      "pharmaceutical drug discovery biotechnology clinical trial FDA approval",
    "space":               "space exploration satellite launch rocket aerospace orbital commercial",
}


def _expand_query(query: str) -> str:
    """
    Expand short or ambiguous queries to improve BGE embedding discrimination.

    Short 1–3 token queries embed into a broad semantic region — the vector
    captures the general concept but lacks specificity.  By appending domain
    synonyms we move the query vector into a tighter sub-region, so cosine
    similarities against description sentences become more discriminative.

    Strategy:
      1. Check the curated _QUERY_EXPANSIONS dict (exact match on lowercase).
      2. If not found and query is ≤3 tokens, apply a generic template that
         adds "companies services platforms industry products" context.
      3. If query is already long (>3 tokens), return it unchanged — it is
         descriptive enough for the BGE model to handle.

    The expanded string is used *only* for encode_query (embedding step).
    The original query is preserved for CE reranking, sector detection, logging,
    and all UI display — users always see what they typed.
    """
    normalized = query.lower().strip()
    if normalized in _QUERY_EXPANSIONS:
        return _QUERY_EXPANSIONS[normalized]
    tokens = normalized.split()
    if len(tokens) <= 3:
        return f"{query} companies services platforms industry products"
    return query

# ── Module-level caches ───────────────────────────────────────────────────────
_cache: dict = {}
_ce_cache: dict = {}


def invalidate_cache():
    _cache.clear()


def _get_cross_encoder():
    """Lazy-load CrossEncoder — import deferred so module loads without the package."""
    if "ce" not in _ce_cache:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required. Run: pip install sentence-transformers torch"
            ) from exc
        _log.info(
            "Loading cross-encoder %s (first run downloads ~90 MB)…",
            CROSS_ENCODER_MODEL_NAME,
        )
        _ce_cache["ce"] = CrossEncoder(CROSS_ENCODER_MODEL_NAME)
        _log.info("Cross-encoder loaded.")
    return _ce_cache["ce"]


def _load_index_and_corpus():
    """Lazy-load dense index + corpus into module cache."""
    if "embeddings" not in _cache:
        if not dense_index_ready():
            raise RuntimeError(
                "Dense index not built. Run build_corpus.py first."
            )
        embeddings, meta = load_dense_index()
        instruments = load_corpus()
        _cache["embeddings"] = embeddings        # (N, 384)
        _cache["tickers"]    = meta["tickers"]   # list[str], same order
        _cache["sentences"]  = meta.get("sentences", {})
        _cache["instruments"] = instruments
    return (
        _cache["embeddings"],
        _cache["tickers"],
        _cache["sentences"],
        _cache["instruments"],
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _is_ticker_query(query: str) -> bool:
    """Detect if query looks like a raw ticker symbol."""
    return bool(re.match(r"^[A-Z]{1,5}(-[A-Z])?$", query.strip().upper()))


def _max_sim_score(
    ticker: str,
    doc_score: float,
    sentence_meta: dict,
    query_vec: np.ndarray,
) -> float:
    """
    Return the maximum cosine similarity between the query and any sentence
    in the instrument's description, or the doc-level score if no sentences exist.

    This is the core fix for multi-topic company dilution:
    - A single document embedding averages all of a company's topics.
      GOOGL's Waymo signal drowns in Search + Cloud + YouTube.
    - By taking the MAX over sentence embeddings, we ask: "does ANY part of
      this description strongly match the query?" — which is the right question
      for thematic/sector queries.
    - The max-sim score is always >= the doc-level score (the doc embedding is
      itself a weighted average, so individual sentences can exceed it).
    """
    entry = sentence_meta.get(ticker)
    if not entry or not entry.get("embeddings"):
        return doc_score

    sent_embs = np.array(entry["embeddings"], dtype=np.float32)  # (S, 384)
    sent_scores = sent_embs @ query_vec                           # (S,)
    return float(max(doc_score, sent_scores.max()))


def _dense_retrieve(
    query_vec: np.ndarray,
    embeddings: np.ndarray,
    tickers: list,
    instruments: list,
    sentence_meta: dict,
    top_k: int,
) -> list[dict]:
    """
    Max-sim cosine similarity retrieval.

    For each document we compute:
      score = max(doc_embedding · query,  max_over_sentences(sent_embedding · query))

    Embeddings and query_vec are already L2-normalised, so dot product = cosine sim.
    Returns list of instrument dicts with added 'dense_score' field, sorted descending.
    """
    doc_scores = embeddings @ query_vec          # shape: (N,)
    inst_map = {inst["ticker"]: inst for inst in instruments}

    # Apply max-sim: for each ticker, score = max(doc_score, best_sentence_score)
    scored = []
    for ticker, doc_score in zip(tickers, doc_scores.tolist()):
        max_score = _max_sim_score(ticker, doc_score, sentence_meta, query_vec)
        scored.append((ticker, max_score))

    scored.sort(key=lambda x: -x[1])
    scored = scored[:top_k]

    candidates = []
    for ticker, score in scored:
        inst = inst_map.get(ticker)
        if inst:
            candidate = dict(inst)
            candidate["dense_score"] = float(score)
            candidates.append(candidate)
    return candidates


def _cross_encode_rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    """
    Re-rank candidates using a cross-encoder (query, description) pair scoring.
    Returns up to top_k candidates, sorted by cross-encoder score descending.

    Normalization: min-max scaling across the candidate pool.
      best  logit → ce_score = 0.95
      worst logit → ce_score = 0.05
    This preserves relative ordering while keeping scores in a readable range,
    and avoids the sigmoid collapse problem where raw MS-MARCO logits (typically
    -5 to +10) all map to near-zero after sigmoid.

    Note: ce_score is used only for sorting candidates here. The fundamentals
    booster (SK-04) receives dense_score (BGE cosine similarity, true 0–1) as
    the sim signal so that sim_score shown to users is semantically meaningful.
    """
    if not candidates:
        return candidates

    cross_encoder = _get_cross_encoder()

    # Build (query, passage) pairs — use full instrument text for richer signal
    passages = [
        f"{c.get('name', '')} {c.get('sector', '')} {c.get('description', '')}"
        for c in candidates
    ]
    pairs = [(query, p) for p in passages]

    raw_scores = np.array(
        cross_encoder.predict(pairs, show_progress_bar=False), dtype=np.float32
    )

    # Min-max scaling: map [min_logit, max_logit] → [0.05, 0.95]
    lo, hi = float(raw_scores.min()), float(raw_scores.max())
    if hi > lo:
        normed = 0.05 + 0.90 * (raw_scores - lo) / (hi - lo)
    else:
        # All candidates scored identically — assign midpoint
        normed = np.full_like(raw_scores, 0.50)

    for cand, ce in zip(candidates, normed.tolist()):
        cand["ce_score"] = float(ce)

    ranked = sorted(candidates, key=lambda c: -c["ce_score"])
    return ranked[:top_k]


def _get_semantic_matches(
    query_vec: np.ndarray,
    ticker: str,
    sentence_meta: dict,
    max_matches: int = SEMANTIC_MATCH_MAX,
    threshold: float = SEMANTIC_MATCH_THRESHOLD,
) -> list[str]:
    """
    Find description sentences that are semantically aligned with the query.

    Uses pre-computed sentence embeddings (from build_dense_index).
    Returns up to max_matches sentence excerpts whose cosine similarity to the
    query exceeds threshold. These are 'phrases from the description that mean
    the same thing as (parts of) the query, even in different words.'
    """
    entry = sentence_meta.get(ticker)
    if not entry:
        return []

    sentences = entry["sentences"]
    embeds    = np.array(entry["embeddings"], dtype=np.float32)  # (S, 384)

    sims = embeds @ query_vec  # cosine sim, shape: (S,)

    # Collect sentences above threshold, sorted best-first
    indexed = sorted(
        [(i, float(s)) for i, s in enumerate(sims) if s >= threshold],
        key=lambda x: -x[1],
    )

    result = []
    for idx, _ in indexed[:max_matches]:
        sentence = sentences[idx]
        # Truncate long sentences with ellipsis for the UI pill
        if len(sentence) > 120:
            sentence = sentence[:117] + "…"
        result.append(sentence)

    return result


# ── Public API ────────────────────────────────────────────────────────────────

def search(query: str, top_n: int = TOP_N_DEFAULT) -> dict:
    """
    Primary search entry point.

    Pipeline:
      ticker query  → exact corpus lookup → return score 1.0
      NL query      → BGE encode (retrieval-specific prefix)
                    → max-sim dense retrieval (top-20, scored by best sentence)
                    → cross-encoder rerank
                    → fundamentals boost
                    → semantic phrase matching per result

    Returns dict: {query_type, results: [...], count}
    Each result includes: ticker, name, sector, market_cap, pe_ratio,
    sim_score, final_score, justification, matching_terms (semantic phrases).
    """
    query = query.strip()
    embeddings, tickers, sentence_meta, instruments = _load_index_and_corpus()

    query_type = "ticker" if _is_ticker_query(query) else "natural_language"

    # ── Exact ticker lookup ───────────────────────────────────────────────────
    if query_type == "ticker":
        ticker_upper = query.upper()
        match = [inst for inst in instruments if inst["ticker"] == ticker_upper]
        if match:
            inst = match[0]
            result = {
                "ticker":     inst["ticker"],
                "name":       inst["name"],
                "sector":     inst.get("sector", "Unknown"),
                "market_cap": inst.get("market_cap", 0),
                "pe_ratio":   inst.get("pe_ratio", 0),
                "sim_score":  1.0,
                "mktcap_score": 1.0,
                "sector_match": False,
                "final_score":  1.0,
                "justification": "Exact ticker match",
                "matching_terms": [],
            }
            log_action(None, "search", f"ticker={ticker_upper} exact_match=True", "success")
            return {"query_type": query_type, "results": [result], "count": 1}
        else:
            # Not in corpus — fall through to NL
            query_type = "natural_language"
            log_action(None, "search", f"ticker={ticker_upper} exact_match=False fallthrough_to_nl", "success")

    # ── Natural language pipeline ─────────────────────────────────────────────

    # Step 0: Query expansion — improve BGE discrimination for short queries.
    # Short phrases (e.g. "food delivery") embed into a broad semantic region.
    # Expansion appends domain synonyms to sharpen the query vector without
    # altering what the user sees.  Original query is kept for all other steps.
    query_for_embed = _expand_query(query)
    query_vec = encode_query(query_for_embed)                  # (384,)

    # Step 1: Max-sim dense retrieval — score by best matching sentence, not avg doc
    n_candidates = max(CROSS_ENCODER_CANDIDATES, top_n * 2)
    candidates = _dense_retrieve(
        query_vec, embeddings, tickers, instruments, sentence_meta, n_candidates
    )

    # Step 2: Cross-encoder reranking over candidates
    candidates = _cross_encode_rerank(query, candidates, top_k=n_candidates)

    # Step 3: Build sim_scores array for fundamentals booster.
    # Use dense_score (BGE cosine similarity, true 0–1 range) not ce_score.
    # The cross-encoder is used only to reorder candidates (step 2); its
    # min-max-scaled output is not a calibrated probability and should not
    # be the number shown to users or thresholded in the relevance gate.
    # dense_score IS a real cosine similarity and maps cleanly to 0–1.
    dense_scores = np.array([c.get("dense_score", 0.0) for c in candidates])

    # Step 3b: Dynamic relevance gate.
    # If all candidates cluster tightly in similarity (common for short queries),
    # a static 0.35 gate passes too many off-topic large-caps.  We raise the gate
    # to (top_sim − TOP_K_GAP) so only results within GAP of the best match pass.
    # Example: "food delivery" top_sim=0.72 → gate=max(0.35, 0.72−0.10)=0.62
    top_sim = float(dense_scores.max()) if len(dense_scores) > 0 else SIM_RELEVANCE_GATE
    effective_gate = max(SIM_RELEVANCE_GATE, top_sim - TOP_K_GAP)

    # Step 4: Fundamentals boost (SK-04) — determines which top_n are relevant
    ranked = boost_scores(dense_scores, candidates, query, relevance_gate=effective_gate)
    top = ranked[:top_n]

    # Step 5: Tiered sort:
    #   Relevant tier  (final_score > 0): sorted by final_score descending.
    #     final_score already incorporates sim (ALPHA=0.75) + market_cap (BETA=0.15)
    #     + sector bonus (GAMMA=0.10), so the most semantically relevant company
    #     naturally ranks first regardless of size.  UBER (sim=0.72) beats
    #     Google (sim=0.56) for "food delivery" even though Google is 20× larger.
    #   Gated tier (final_score == 0): sorted by market_cap descending as a
    #     neutral ordering for companies that didn't make the cut.
    def _sort_key(r):
        fs = r.get("final_score", 0.0)
        return (1, fs) if fs > 0 else (0, r.get("market_cap", 0))

    top = sorted(top, key=_sort_key, reverse=True)

    # Step 6: Semantic phrase matching — which description passages align with query?
    for result in top:
        result["matching_terms"] = _get_semantic_matches(
            query_vec, result["ticker"], sentence_meta
        )

    log_action(
        None, "search",
        f"q={query!r} type={query_type} top_n={top_n} results={len(top)}",
        "success",
    )
    return {"query_type": query_type, "results": top, "count": len(top)}
