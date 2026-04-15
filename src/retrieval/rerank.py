"""Lightweight reranking based on chunk type and query intent, plus optional CrossEncoder."""

import re
from typing import Any, Optional, Callable
from dataclasses import dataclass, field
from functools import lru_cache
from loguru import logger


# Default CrossEncoder model (small, fast, good quality)
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANK_CANDIDATES = 80
DEFAULT_RERANK_BATCH_SIZE = 16  # CPU-friendly batch size
DEFAULT_RERANK_MAX_CHARS = 512  # Truncate text to this length for efficiency

# Phase 1: Conditional rerank defaults
DEFAULT_RERANK_SKIP_MARGIN = 0.15  # Skip rerank if score margin exceeds this
DEFAULT_TWO_STAGE_TOP_N = 20  # Candidates for second stage (cross-encoder)


@dataclass
class ConditionalRerankConfig:
    """Configuration for conditional and two-stage reranking.

    Phase 1 improvements:
    - Skip reranking when retrieval is confident (top-1 agreement + margin)
    - Two-stage reranking to reduce cross-encoder workload
    - Use text_rerank field for better reranker signal
    """
    # Conditional skip settings
    skip_when_top1_agrees: bool = True  # Skip if dense and sparse agree on top-1
    skip_margin_threshold: float = DEFAULT_RERANK_SKIP_MARGIN  # Skip if margin exceeds this

    # Two-stage reranking
    two_stage_enabled: bool = True
    two_stage_top_n: int = DEFAULT_TWO_STAGE_TOP_N  # Candidates for cross-encoder

    # Text selection for reranking
    prefer_text_rerank: bool = True  # Use text_rerank field if available


@dataclass
class RerankDecision:
    """Result of conditional rerank decision."""
    should_rerank: bool
    reason: str
    dense_top1: Optional[str] = None
    sparse_top1: Optional[str] = None
    dense_margin: float = 0.0
    sparse_margin: float = 0.0


def check_should_rerank(
    dense_results: list,
    sparse_results: list,
    config: Optional[ConditionalRerankConfig] = None,
) -> RerankDecision:
    """Decide whether to skip reranking based on retrieval confidence.

    Conditions to skip reranking:
    1. Dense and sparse agree on top-1 chunk_id
    2. AND at least one has margin > threshold

    Args:
        dense_results: Results from dense retrieval
        sparse_results: Results from sparse retrieval
        config: Conditional rerank configuration

    Returns:
        RerankDecision with skip reason and details
    """
    if config is None:
        config = ConditionalRerankConfig()

    decision = RerankDecision(should_rerank=True, reason="default")

    # Need at least 2 results to compute margin
    if len(dense_results) < 2 or len(sparse_results) < 2:
        decision.reason = "insufficient results for confidence check"
        return decision

    # Get top-1 from each
    dense_top1 = dense_results[0].chunk_id if dense_results else None
    sparse_top1 = sparse_results[0].chunk_id if sparse_results else None

    decision.dense_top1 = dense_top1
    decision.sparse_top1 = sparse_top1

    # Compute margins (difference between top-1 and top-2 scores)
    dense_margin = 0.0
    sparse_margin = 0.0

    if len(dense_results) >= 2:
        # Normalize margin by top-1 score to make it relative
        top1_score = dense_results[0].score
        top2_score = dense_results[1].score
        if top1_score > 0:
            dense_margin = (top1_score - top2_score) / top1_score

    if len(sparse_results) >= 2:
        top1_score = sparse_results[0].score
        top2_score = sparse_results[1].score
        if top1_score > 0:
            sparse_margin = (top1_score - top2_score) / top1_score

    decision.dense_margin = dense_margin
    decision.sparse_margin = sparse_margin

    # Check skip conditions
    if config.skip_when_top1_agrees:
        if dense_top1 and sparse_top1 and dense_top1 == sparse_top1:
            # Top-1 agrees - check margin
            if (dense_margin > config.skip_margin_threshold or
                sparse_margin > config.skip_margin_threshold):
                decision.should_rerank = False
                decision.reason = (
                    f"top1 agrees ({dense_top1}), "
                    f"margin: dense={dense_margin:.3f}, sparse={sparse_margin:.3f}"
                )
                return decision

    return decision


def get_rerank_text(
    chunk: dict,
    prefer_text_rerank: bool = True,
) -> str:
    """Get the best text representation of a chunk for reranking.

    Priority:
    1. text_rerank (if available and prefer_text_rerank=True)
    2. text (original chunk text)

    Args:
        chunk: Chunk dictionary with text and optional text_rerank
        prefer_text_rerank: Whether to prefer text_rerank if available

    Returns:
        Text string to use for reranking
    """
    if prefer_text_rerank:
        text_rerank = chunk.get('text_rerank')
        if text_rerank:
            return text_rerank

    return chunk.get('text', '')


@lru_cache(maxsize=1)
def get_cross_encoder(model_name: str = DEFAULT_RERANK_MODEL):
    """
    Load CrossEncoder model with caching (loaded once per process).

    Returns None if loading fails (graceful fallback).
    """
    try:
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading CrossEncoder model: {model_name}")
        model = CrossEncoder(model_name)
        logger.info(f"CrossEncoder loaded successfully")
        return model
    except ImportError:
        logger.warning("sentence_transformers not installed, CrossEncoder reranking disabled")
        return None
    except Exception as e:
        logger.warning(f"Failed to load CrossEncoder model '{model_name}': {e}")
        return None


@dataclass
class CrossEncoderResult:
    """Result from CrossEncoder reranking."""
    chunk_id: str
    text: str
    original_score: float
    original_rank: int
    rerank_score: float
    final_rank: int


def cross_encoder_rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 10,
    model_name: str = DEFAULT_RERANK_MODEL,
    scorer: Optional[Callable] = None,
    batch_size: int = DEFAULT_RERANK_BATCH_SIZE,
    max_chars: int = DEFAULT_RERANK_MAX_CHARS,
    prefer_text_rerank: bool = True,
) -> list[CrossEncoderResult]:
    """
    Rerank candidates using CrossEncoder with batched scoring.

    Args:
        query: Search query
        candidates: List of dicts with 'chunk_id', 'text', 'score', 'rank'
                   Optional: 'text_rerank' for enhanced reranking text
        top_k: Number of results to return
        model_name: CrossEncoder model name
        scorer: Optional custom scorer function (for testing).
                If provided, takes (query, texts) and returns list of scores.
        batch_size: Batch size for CrossEncoder scoring (default 16)
        max_chars: Max chars to use from each text (default 512)
        prefer_text_rerank: Use text_rerank field if available (Phase 1)

    Returns:
        List of CrossEncoderResult sorted by rerank score
    """
    if not candidates:
        return []

    # Get texts for scoring - prefer text_rerank if available
    texts = []
    for c in candidates:
        text = get_rerank_text(c, prefer_text_rerank)
        texts.append(text[:max_chars])

    # Use custom scorer if provided (for testing), otherwise use CrossEncoder
    if scorer is not None:
        scores = scorer(query, texts)
    else:
        model = get_cross_encoder(model_name)
        if model is None:
            # Fallback: preserve original order
            logger.debug("CrossEncoder not available, preserving original order")
            return [
                CrossEncoderResult(
                    chunk_id=c['chunk_id'],
                    text=c.get('text', ''),
                    original_score=c.get('score', 0.0),
                    original_rank=c.get('rank', i + 1),
                    rerank_score=c.get('score', 0.0),
                    final_rank=i + 1,
                )
                for i, c in enumerate(candidates[:top_k])
            ]

        # Score all (query, text) pairs in batches
        pairs = [(query, text) for text in texts]
        scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)

    # Combine with original data
    scored = []
    for i, (cand, score) in enumerate(zip(candidates, scores)):
        scored.append({
            'chunk_id': cand['chunk_id'],
            'text': cand.get('text', ''),
            'original_score': cand.get('score', 0.0),
            'original_rank': cand.get('rank', i + 1),
            'rerank_score': float(score),
        })

    # Sort by rerank score descending, stable tie-break by chunk_id
    scored.sort(key=lambda x: (-x['rerank_score'], x['chunk_id']))

    # Create results with final ranks
    results = []
    for rank, item in enumerate(scored[:top_k], 1):
        results.append(CrossEncoderResult(
            chunk_id=item['chunk_id'],
            text=item['text'],
            original_score=item['original_score'],
            original_rank=item['original_rank'],
            rerank_score=item['rerank_score'],
            final_rank=rank,
        ))

    logger.debug(
        f"CrossEncoder reranked {len(candidates)} candidates -> {len(results)} results"
    )

    return results


def two_stage_rerank(
    query: str,
    candidates: list[dict],
    chunk_lookup: dict[str, dict],
    config: Optional[ConditionalRerankConfig] = None,
    top_k: int = 10,
    model_name: str = DEFAULT_RERANK_MODEL,
    scorer: Optional[Callable] = None,
    batch_size: int = DEFAULT_RERANK_BATCH_SIZE,
    max_chars: int = DEFAULT_RERANK_MAX_CHARS,
) -> tuple[list[CrossEncoderResult], bool]:
    """Two-stage reranking to reduce cross-encoder workload.

    Stage 1: Select top_n candidates from initial pool using original scores
    Stage 2: Apply cross-encoder only to top_n

    Args:
        query: Search query
        candidates: Full list of candidate dicts
        chunk_lookup: Dict mapping chunk_id to chunk data
        config: Conditional rerank configuration
        top_k: Final number of results
        model_name: CrossEncoder model name
        scorer: Optional custom scorer for testing
        batch_size: Batch size for cross-encoder
        max_chars: Max chars per text

    Returns:
        Tuple of (reranked_results, was_reranked)
    """
    if config is None:
        config = ConditionalRerankConfig()

    if not candidates:
        return [], False

    # Stage 1: Select top_n candidates
    stage1_n = config.two_stage_top_n if config.two_stage_enabled else len(candidates)
    stage1_n = min(stage1_n, len(candidates))

    # Sort by original score for stage 1 selection
    sorted_candidates = sorted(
        candidates,
        key=lambda x: (-x.get('score', 0.0), x['chunk_id'])
    )
    stage1_candidates = sorted_candidates[:stage1_n]

    # Enrich with text_rerank if available
    enriched_candidates = []
    for cand in stage1_candidates:
        chunk_id = cand['chunk_id']
        chunk = chunk_lookup.get(chunk_id, {})
        enriched = {
            **cand,
            'text': chunk.get('text', cand.get('text', '')),
            'text_rerank': chunk.get('text_rerank'),
        }
        enriched_candidates.append(enriched)

    # Stage 2: Cross-encoder reranking
    results = cross_encoder_rerank(
        query=query,
        candidates=enriched_candidates,
        top_k=top_k,
        model_name=model_name,
        scorer=scorer,
        batch_size=batch_size,
        max_chars=max_chars,
        prefer_text_rerank=config.prefer_text_rerank,
    )

    logger.debug(
        f"Two-stage rerank: {len(candidates)} -> {stage1_n} stage1 -> {len(results)} final"
    )

    return results, True


@dataclass
class RerankedResult:
    """Reranked retrieval result."""
    chunk_id: str
    original_score: float
    original_rank: int
    boost_factor: float
    final_score: float
    final_rank: int
    chunk_type: str
    boost_reason: str


# Default patterns that suggest numeric/table queries
DEFAULT_NUMERIC_PATTERNS = [
    r'\btable\b',
    r'\bvalue\b',
    r'\bnumber\b',
    r'\bsum\b',
    r'\btotal\b',
    r'\baverage\b',
    r'\bmean\b',
    r'\bpercent\b',
    r'\b%\b',
    r'\bhow many\b',
    r'\bhow much\b',
    r'\bcount\b',
    r'\bstatistic\b',
    r'\bfigure\b',
    r'\bdata\b',
    r'\bquantity\b',
    r'\bamount\b',
    r'\brate\b',
    r'\bratio\b',
]


def detect_query_intent(
    query: str,
    patterns: list[str] = None,
) -> tuple[str, bool]:
    """
    Detect if query is asking for numeric/table information.

    Args:
        query: Search query
        patterns: Regex patterns to match

    Returns:
        Tuple of (intent_type, is_numeric_query)
    """
    if patterns is None:
        patterns = DEFAULT_NUMERIC_PATTERNS

    query_lower = query.lower()

    for pattern in patterns:
        if re.search(pattern, query_lower, re.IGNORECASE):
            return "numeric", True

    return "general", False


def rerank_results(
    results: list[Any],
    chunk_lookup: dict[str, dict],
    query: str,
    boost_tables_for_numeric: bool = True,
    table_boost_factor: float = 1.3,
    numeric_patterns: list[str] = None,
) -> list[RerankedResult]:
    """
    Rerank results based on chunk type and query intent.

    For numeric queries, tables get a boost. Otherwise, paragraphs
    may be slightly preferred for narrative answers.

    Args:
        results: List of fusion results with chunk_id
        chunk_lookup: Dict mapping chunk_id to chunk dict (with chunk_type)
        query: Original query
        boost_tables_for_numeric: Whether to boost tables for numeric queries
        table_boost_factor: Boost multiplier for tables
        numeric_patterns: Custom patterns for numeric detection

    Returns:
        List of RerankedResult
    """
    intent, is_numeric = detect_query_intent(query, numeric_patterns)

    reranked = []

    for result in results:
        chunk_id = result.chunk_id
        chunk = chunk_lookup.get(chunk_id, {})
        chunk_type = chunk.get("chunk_type", "paragraph")

        # Determine boost
        boost = 1.0
        boost_reason = "none"

        if boost_tables_for_numeric and is_numeric:
            if chunk_type == "table":
                boost = table_boost_factor
                boost_reason = f"table boost for numeric query ({intent})"

        # Calculate final score
        original_score = getattr(result, 'rrf_score', getattr(result, 'score', 0.0))
        final_score = original_score * boost

        reranked.append({
            'chunk_id': chunk_id,
            'original_score': original_score,
            'original_rank': getattr(result, 'final_rank', getattr(result, 'rank', 0)),
            'boost_factor': boost,
            'final_score': final_score,
            'chunk_type': chunk_type,
            'boost_reason': boost_reason,
        })

    # Re-sort by final score
    reranked.sort(key=lambda x: x['final_score'], reverse=True)

    # Create final results with new ranks
    final_results = []
    for rank, item in enumerate(reranked, 1):
        final_results.append(RerankedResult(
            chunk_id=item['chunk_id'],
            original_score=item['original_score'],
            original_rank=item['original_rank'],
            boost_factor=item['boost_factor'],
            final_score=item['final_score'],
            final_rank=rank,
            chunk_type=item['chunk_type'],
            boost_reason=item['boost_reason'],
        ))

    # Log if any reranking happened
    boosted_count = sum(1 for r in final_results if r.boost_factor != 1.0)
    if boosted_count > 0:
        logger.debug(f"Reranked: {boosted_count} results boosted for {intent} query")

    return final_results


class Reranker:
    """
    Configurable reranker for retrieval results.
    """

    def __init__(
        self,
        boost_tables_for_numeric: bool = True,
        table_boost_factor: float = 1.3,
        numeric_patterns: list[str] = None,
    ):
        self.boost_tables = boost_tables_for_numeric
        self.table_boost = table_boost_factor
        self.numeric_patterns = numeric_patterns or DEFAULT_NUMERIC_PATTERNS

    def rerank(
        self,
        results: list[Any],
        chunk_lookup: dict[str, dict],
        query: str,
    ) -> list[RerankedResult]:
        """Rerank results based on configuration."""
        return rerank_results(
            results,
            chunk_lookup,
            query,
            boost_tables_for_numeric=self.boost_tables,
            table_boost_factor=self.table_boost,
            numeric_patterns=self.numeric_patterns,
        )

    def with_chunk_text(
        self,
        reranked: list[RerankedResult],
        chunk_lookup: dict[str, dict],
    ) -> list[dict]:
        """
        Add chunk text to reranked results for output.

        Returns list of dicts with all result info plus chunk text.
        """
        results_with_text = []

        for r in reranked:
            chunk = chunk_lookup.get(r.chunk_id, {})
            result_dict = {
                'chunk_id': r.chunk_id,
                'text': chunk.get('text', ''),
                'source_pdf': chunk.get('source_pdf', ''),
                'section_path': chunk.get('section_path', []),
                'chunk_type': r.chunk_type,
                'score': r.final_score,
                'rank': r.final_rank,
                'boost_applied': r.boost_factor != 1.0,
            }
            results_with_text.append(result_dict)

        return results_with_text
