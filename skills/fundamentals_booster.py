"""
SK-04: Fundamentals Booster
Version: 0.4.0
Applies a relevance boost based on market cap and sector keyword matching.
final_score = ALPHA * sim_score + BETA * mktcap_norm + GAMMA * sector_match

Weights (config.py): ALPHA=0.75 (semantic), BETA=0.15 (market cap), GAMMA=0.10 (sector).
Semantic similarity is the dominant signal; market cap is a tiebreaker only.

Relevance gate: if sim_score < gate, final_score is forced to 0.0 and the result
is labelled "Semantically irrelevant".  The gate value is supplied by the caller
(search_retrieval.py) as a dynamic threshold:
  gate = max(SIM_RELEVANCE_GATE, top_sim − TOP_K_GAP)
This rises automatically for short queries where all candidates cluster tightly,
preventing large-cap noise from slipping through.  Falls back to SIM_RELEVANCE_GATE
when called directly (e.g. from tests).
"""
import math
import re
import numpy as np
from config import ALPHA, BETA, GAMMA, SIM_RELEVANCE_GATE
from skills.logger import _log

# Sector keyword map: query terms → sector labels
SECTOR_KEYWORDS = {
    "technology": "Technology",
    "tech": "Technology",
    "semiconductor": "Technology",
    "chip": "Technology",
    "software": "Technology",
    "cloud": "Technology",
    "ai": "Technology",
    "artificial intelligence": "Technology",
    "healthcare": "Healthcare",
    "pharma": "Healthcare",
    "biotech": "Healthcare",
    "drug": "Healthcare",
    "medical": "Healthcare",
    "finance": "Financial Services",
    "bank": "Financial Services",
    "financial": "Financial Services",
    "insurance": "Financial Services",
    "energy": "Energy",
    "oil": "Energy",
    "gas": "Energy",
    "consumer": "Consumer Cyclical",
    "retail": "Consumer Cyclical",
    "ecommerce": "Consumer Cyclical",
    "industrial": "Industrials",
    "defense": "Industrials",
    "aerospace": "Industrials",
    "communication": "Communication Services",
    "media": "Communication Services",
    "telecom": "Communication Services",
    "utilities": "Utilities",
    "real estate": "Real Estate",
    "reit": "Real Estate",
}


def _detect_sector_from_query(query: str) -> str | None:
    q = query.lower()
    for kw, sector in SECTOR_KEYWORDS.items():
        if kw in q:
            return sector
    return None


def _normalize_market_caps(instruments: list[dict]) -> dict[str, float]:
    caps = {inst["ticker"]: inst.get("market_cap") or 0 for inst in instruments}
    max_cap = max(caps.values()) if caps else 1
    return {t: (math.log1p(v) / math.log1p(max_cap)) if max_cap > 0 else 0.0
            for t, v in caps.items()}


def boost_scores(
    sim_scores: np.ndarray,
    instruments: list[dict],
    query: str,
    relevance_gate: float | None = None,
) -> list[dict]:
    """
    Combine semantic similarity with fundamental boosts.
    Returns list of dicts sorted by final_score descending.

    Args:
        sim_scores:     BGE cosine similarities, one per instrument (true 0–1 range).
        instruments:    Instrument dicts in the same order as sim_scores.
        query:          Original user query (used for sector detection).
        relevance_gate: Override the static SIM_RELEVANCE_GATE for this call.
                        Pass the dynamic gate computed in search_retrieval.py:
                          gate = max(SIM_RELEVANCE_GATE, top_sim − TOP_K_GAP)
                        If None, falls back to the config default (used in tests).

    Relevance gate:
      If sim_score < gate, the result is considered semantically irrelevant and
      its final_score is forced to 0.0 regardless of market cap or sector match.
      This prevents Apple or Microsoft from appearing in a "weight loss drugs"
      search purely because they are large companies.
    """
    gate = relevance_gate if relevance_gate is not None else SIM_RELEVANCE_GATE
    target_sector = _detect_sector_from_query(query)
    mktcap_norm = _normalize_market_caps(instruments)

    results = []
    for i, inst in enumerate(instruments):
        sim = float(sim_scores[i])
        mkt = mktcap_norm.get(inst["ticker"], 0.0)
        sector_match = 1.0 if (target_sector and inst.get("sector") == target_sector) else 0.0

        # ── Relevance gate ────────────────────────────────────────────────────
        # A company must have a minimum cosine similarity to the query before
        # fundamentals boosts can apply.  Without this gate, a large-cap company
        # with sim ≈ 0.0 would still receive final ≈ BETA * mktcap_norm ≈ 0.15+
        # and crowd out genuinely relevant smaller-cap companies.
        if sim < gate:
            results.append({
                "ticker": inst["ticker"],
                "name": inst["name"],
                "sector": inst.get("sector", "Unknown"),
                "market_cap": inst.get("market_cap", 0),
                "pe_ratio": inst.get("pe_ratio", 0),
                "sim_score": round(sim, 4),
                "mktcap_score": round(mkt, 4),
                "sector_match": bool(sector_match),
                "final_score": 0.0,
                "justification": f"Semantically irrelevant (sim={sim:.3f} < threshold {gate:.3f})",
            })
            continue

        final = ALPHA * sim + BETA * mkt + GAMMA * sector_match

        justification_parts = [f"semantic similarity {sim:.2f}"]
        if mkt > 0.5:
            justification_parts.append("large-cap boost")
        if sector_match:
            justification_parts.append(f"sector match ({target_sector})")

        results.append({
            "ticker": inst["ticker"],
            "name": inst["name"],
            "sector": inst.get("sector", "Unknown"),
            "market_cap": inst.get("market_cap", 0),
            "pe_ratio": inst.get("pe_ratio", 0),
            "sim_score": round(sim, 4),
            "mktcap_score": round(mkt, 4),
            "sector_match": bool(sector_match),
            "final_score": round(final, 4),
            "justification": "; ".join(justification_parts),
        })

    results.sort(key=lambda x: x["final_score"], reverse=True)
    _log.info(
        "Boosted %d instruments (gate=%.2f), target_sector=%s",
        len(results), gate, target_sector,
    )
    return results
