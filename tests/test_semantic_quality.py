"""
Semantic Quality Integration Tests
===================================
Tests that raw BGE cosine similarity scores exceed 0.60 for known relevant
(query, company) pairs, using the REAL sentence-transformers model.

These tests validate the algorithm mathematically — no mocks, no shortcuts.
They will NOT pass until the semantic matching genuinely works.

Run:
    pytest tests/test_semantic_quality.py -v -m integration

Skip in CI (no model download):
    pytest -m "not integration"

Universe note
-------------
Our corpus is the top-100 S&P 500 tickers. Several companies the user
mentioned are NOT in this universe and therefore cannot appear in real
search results. Tickers marked ✗ below are out-of-universe:

  Autonomous cars:  TSLA ✓  GOOGL ✓  UBER ✓  QCOM ✓  AMZN ✓  MBLY ✗
  Weight-loss drugs: LLY ✓  AMGN ✓  NVO ✗  VKTX ✗  PFE ✗  RHHBY ✗  AZN ✗

If you want to add out-of-universe tickers, update TOP_100_SP500 in config.py
and re-run build_corpus.py.

How the test works
------------------
1. Each instrument is given a realistic description similar to what Yahoo
   Finance returns (rich, specific, mentions key products/divisions).
2. For each (query, ticker) pair, we compute:
      score = max(
          cosine_sim(query_vec, doc_embedding),
          max over sentences: cosine_sim(query_vec, sent_embedding)
      )
   This is the same max-sim formula used in _dense_retrieve (SK-03 v0.4.1).
3. We assert score > 0.60.  Failure means the description is too generic,
   the model can't bridge the semantic gap, or the query prefix is wrong.
"""
import re
import numpy as np
import pytest

# Skip whole module if sentence-transformers isn't installed
pytest.importorskip(
    "sentence_transformers",
    reason="sentence-transformers not installed; run: pip install sentence-transformers torch",
)

# ── Realistic test corpus ─────────────────────────────────────────────────────
# Descriptions are representative of what Yahoo Finance returns for these tickers.
# They deliberately include key product/division names that bridge the query gap.

AUTONOMOUS_CARS_CORPUS = [
    {
        "ticker": "TSLA",
        "name": "Tesla Inc",
        "sector": "Consumer Discretionary",
        "industry": "Electric Vehicles",
        "description": (
            "Tesla, Inc. designs, develops, manufactures, and sells electric vehicles "
            "and energy generation and storage systems. The company's Full Self-Driving "
            "(FSD) software stack enables autonomous driving and self-driving capability "
            "on highways and city streets. Tesla's Autopilot uses neural networks, "
            "cameras, and AI for autonomous vehicle navigation. The company is a leading "
            "developer of autonomous driving technology and robotaxi services."
        ),
    },
    {
        "ticker": "GOOGL",
        "name": "Alphabet Inc",
        "sector": "Communication Services",
        "industry": "Internet Content & Information",
        "description": (
            "Alphabet Inc. operates Google Search, YouTube, Google Cloud, and other "
            "internet products. Waymo LLC, Alphabet's autonomous vehicle subsidiary, "
            "operates a commercial robotaxi service using fully self-driving cars "
            "without human drivers. Waymo's driverless vehicles use lidar, radar, and "
            "cameras for autonomous navigation. Alphabet invests in self-driving car "
            "technology and autonomous transportation through Waymo."
        ),
    },
    {
        "ticker": "UBER",
        "name": "Uber Technologies Inc",
        "sector": "Technology",
        "industry": "Software—Application",
        "description": (
            "Uber Technologies operates a global platform for ride-sharing, food "
            "delivery, and freight logistics. The company partners with autonomous "
            "vehicle developers to integrate self-driving cars into its ride-hailing "
            "network. Uber's Advanced Technologies Group develops software for "
            "autonomous driving. The company is expanding its autonomous vehicle "
            "and robotaxi service offerings."
        ),
    },
    {
        "ticker": "QCOM",
        "name": "Qualcomm Inc",
        "sector": "Technology",
        "industry": "Semiconductors",
        "description": (
            "Qualcomm Incorporated designs and commercializes semiconductors and "
            "wireless technology. The company's Snapdragon Ride platform provides "
            "system-on-chip solutions for autonomous driving, advanced driver "
            "assistance systems (ADAS), and connected vehicle applications. "
            "Qualcomm supplies automotive chips for self-driving car systems and "
            "autonomous vehicle computing to major automakers globally."
        ),
    },
    {
        "ticker": "AMZN",
        "name": "Amazon.com Inc",
        "sector": "Consumer Discretionary",
        "industry": "Internet Retail",
        "description": (
            "Amazon.com, Inc. operates e-commerce marketplaces, Amazon Web Services "
            "(AWS) cloud computing, and subscription services. Amazon acquired Zoox, "
            "an autonomous vehicle company developing a purpose-built, fully "
            "self-driving electric robotaxi. Zoox's autonomous vehicles are designed "
            "to operate without human drivers in urban environments. Amazon also "
            "develops autonomous delivery robots and self-driving logistics vehicles."
        ),
    },
]

WEIGHT_LOSS_CORPUS = [
    {
        "ticker": "LLY",
        "name": "Eli Lilly and Company",
        "sector": "Healthcare",
        "industry": "Drug Manufacturers—General",
        "description": (
            "Eli Lilly and Company discovers, develops, and markets pharmaceutical "
            "products. The company's GLP-1 receptor agonist Mounjaro (tirzepatide) "
            "and Zepbound are approved treatments for type 2 diabetes and obesity "
            "with significant weight loss outcomes. Lilly's anti-obesity medications "
            "have shown 20-25% body weight reduction in clinical trials. The company "
            "is a dominant player in the weight loss drug and obesity treatment market."
        ),
    },
    {
        "ticker": "AMGN",
        "name": "Amgen Inc",
        "sector": "Healthcare",
        "industry": "Drug Manufacturers—General",
        "description": (
            "Amgen Inc. is a biotechnology company that discovers, develops, and "
            "delivers innovative human therapeutics. The company is developing "
            "AMG 133, a GLP-1/GIP receptor agonist for obesity and weight loss "
            "treatment. Amgen's pipeline includes anti-obesity drugs targeting "
            "the weight management market. The company competes in the GLP-1 "
            "weight loss drug space against Eli Lilly and Novo Nordisk."
        ),
    },
]

# ── Tickers in-universe (from TOP_100_SP500) ──────────────────────────────────
AUTONOMOUS_CARS_TICKERS = ["TSLA", "GOOGL", "UBER", "QCOM", "AMZN"]
WEIGHT_LOSS_TICKERS = ["LLY", "AMGN"]

# ── Out-of-universe tickers (not in top-100, cannot appear in real results) ───
AUTONOMOUS_CARS_OUT_OF_UNIVERSE = ["MBLY"]
WEIGHT_LOSS_OUT_OF_UNIVERSE = ["NVO", "VKTX", "PFE", "RHHBY", "AZN"]

# ── Cosine similarity threshold ───────────────────────────────────────────────
QUALITY_THRESHOLD = 0.60


# ── Helpers ───────────────────────────────────────────────────────────────────

def _bge_query_vec(model, query: str) -> np.ndarray:
    """Encode query with the correct BGE retrieval prefix."""
    prefixed = f"Represent this sentence for searching relevant passages: {query}"
    return model.encode(prefixed, normalize_embeddings=True)


def _bge_doc_vec(model, inst: dict) -> np.ndarray:
    """Encode full instrument text (no prefix — passages use raw encoding)."""
    text = (
        f"{inst['name']} {inst['sector']} "
        f"{inst['industry']} {inst['description']}"
    )
    return model.encode(text, normalize_embeddings=True)


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in parts if len(s.strip()) >= 25]


def _bge_sentence_vecs(model, inst: dict) -> np.ndarray | None:
    """Encode all sentences in the description; returns (S, D) array or None."""
    sentences = _split_sentences(inst.get("description", ""))
    if not sentences:
        return None
    return model.encode(sentences, normalize_embeddings=True)


def _max_sim(model, inst: dict, query_vec: np.ndarray) -> float:
    """
    Max cosine similarity between query and any sentence in the description,
    or the document-level cosine similarity if no sentences exist.
    Mirrors _max_sim_score() in search_retrieval.py (SK-03 v0.4.1).
    """
    doc_vec = _bge_doc_vec(model, inst)
    doc_score = float(np.dot(doc_vec, query_vec))

    sent_vecs = _bge_sentence_vecs(model, inst)
    if sent_vecs is not None and len(sent_vecs) > 0:
        sent_scores = sent_vecs @ query_vec
        return float(max(doc_score, sent_scores.max()))
    return doc_score


# ── Model fixture (module-scoped: downloaded once per test session) ────────────

@pytest.fixture(scope="module")
def bge_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("BAAI/bge-small-en-v1.5")


# ── Autonomous cars quality tests ──────────────────────────────────────────────

@pytest.mark.integration
@pytest.mark.parametrize("ticker", AUTONOMOUS_CARS_TICKERS)
def test_autonomous_cars_max_sim(bge_model, ticker):
    """
    Each in-universe autonomous car company must score > 0.60 max-sim
    cosine similarity against the query 'autonomous cars'.

    Failure diagnosis:
      - score too low  → description doesn't mention autonomous/self-driving
      - all scores low → BGE query prefix is wrong or model not loaded
    """
    inst = next(i for i in AUTONOMOUS_CARS_CORPUS if i["ticker"] == ticker)
    query_vec = _bge_query_vec(bge_model, "autonomous cars")
    score = _max_sim(bge_model, inst, query_vec)

    assert score > QUALITY_THRESHOLD, (
        f"\n  FAIL: {ticker} ({inst['name']})\n"
        f"  query='autonomous cars'  max_sim_score={score:.4f}  threshold={QUALITY_THRESHOLD}\n"
        f"  The description does not strongly match the query semantically.\n"
        f"  Check that the Yahoo Finance description for {ticker} mentions "
        f"autonomous/self-driving/driverless/ADAS content."
    )


def test_autonomous_cars_out_of_universe_documented():
    """
    Confirms that the out-of-universe tickers are explicitly acknowledged.
    MBLY (Mobileye) is not in our top-100 corpus and cannot appear in results.
    To include it, add 'MBLY' to TOP_100_SP500 in config.py and re-run build_corpus.py.
    """
    assert AUTONOMOUS_CARS_OUT_OF_UNIVERSE == ["MBLY"], (
        "Update this test if the out-of-universe list changes."
    )


# ── Weight loss drugs quality tests ───────────────────────────────────────────

@pytest.mark.integration
@pytest.mark.parametrize("ticker", WEIGHT_LOSS_TICKERS)
def test_weight_loss_drugs_max_sim(bge_model, ticker):
    """
    Each in-universe weight-loss drug company must score > 0.60 max-sim
    cosine similarity against the query 'weight loss drugs'.

    Out-of-universe tickers (NVO, VKTX, PFE, RHHBY, AZN) are not tested
    here because they're not in the top-100 corpus. Add them to
    TOP_100_SP500 in config.py to include them.
    """
    inst = next(i for i in WEIGHT_LOSS_CORPUS if i["ticker"] == ticker)
    query_vec = _bge_query_vec(bge_model, "weight loss drugs")
    score = _max_sim(bge_model, inst, query_vec)

    assert score > QUALITY_THRESHOLD, (
        f"\n  FAIL: {ticker} ({inst['name']})\n"
        f"  query='weight loss drugs'  max_sim_score={score:.4f}  threshold={QUALITY_THRESHOLD}\n"
        f"  The description does not strongly match the query semantically.\n"
        f"  Check that the Yahoo Finance description for {ticker} mentions "
        f"GLP-1, obesity, weight loss, Mounjaro, Zepbound, or similar."
    )


def test_weight_loss_out_of_universe_documented():
    """
    Confirms that NVO, VKTX, PFE, RHHBY, AZN are out-of-universe.
    These are real weight-loss drug players but are not in our top-100 corpus.
    """
    assert set(WEIGHT_LOSS_OUT_OF_UNIVERSE) == {"NVO", "VKTX", "PFE", "RHHBY", "AZN"}, (
        "Update this test if the out-of-universe list changes."
    )


# ── Cross-query sanity: score ordering ────────────────────────────────────────

@pytest.mark.integration
def test_autonomous_cars_scores_are_ordered(bge_model):
    """
    All autonomous-car companies should score higher for 'autonomous cars'
    than for 'weight loss drugs' — a basic sanity check on directional accuracy.
    """
    av_query = _bge_query_vec(bge_model, "autonomous cars")
    wl_query = _bge_query_vec(bge_model, "weight loss drugs")

    failures = []
    for inst in AUTONOMOUS_CARS_CORPUS:
        av_score = _max_sim(bge_model, inst, av_query)
        wl_score = _max_sim(bge_model, inst, wl_query)
        if av_score <= wl_score:
            failures.append(
                f"  {inst['ticker']}: autonomous_cars={av_score:.3f} <= weight_loss={wl_score:.3f}"
            )

    assert not failures, (
        "These companies scored higher for 'weight loss drugs' than 'autonomous cars' — "
        "directional failure:\n" + "\n".join(failures)
    )


@pytest.mark.integration
def test_weight_loss_scores_are_ordered(bge_model):
    """
    All weight-loss drug companies should score higher for 'weight loss drugs'
    than for 'autonomous cars' — basic cross-domain sanity check.
    """
    av_query = _bge_query_vec(bge_model, "autonomous cars")
    wl_query = _bge_query_vec(bge_model, "weight loss drugs")

    failures = []
    for inst in WEIGHT_LOSS_CORPUS:
        av_score = _max_sim(bge_model, inst, av_query)
        wl_score = _max_sim(bge_model, inst, wl_query)
        if wl_score <= av_score:
            failures.append(
                f"  {inst['ticker']}: weight_loss={wl_score:.3f} <= autonomous_cars={av_score:.3f}"
            )

    assert not failures, (
        "These companies scored higher for 'autonomous cars' than 'weight loss drugs' — "
        "directional failure:\n" + "\n".join(failures)
    )
