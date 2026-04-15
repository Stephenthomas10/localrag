"""Normalized score fusion for hybrid retrieval with query-aware gating."""

import re
from typing import Any, Optional
from dataclasses import dataclass
from loguru import logger


# Query patterns that suggest numeric/structured data (favor sparse/BM25)
NUMERIC_QUERY_PATTERNS = [
    r'\b\d+(?:\.\d+)?%?\b',     # Numbers: 100, 3.14, 25%
    r'\$[\d,]+(?:\.\d+)?',       # Currency: $100, $1,000.50
    r'\b(?:id|code|number|num|#)\b',  # ID patterns
    r'\btable\b',
    r'\bfigure\b',
    r'\brow\b',
    r'\bcolumn\b',
    r'\bpercent(?:age)?\b',
    r'\brate\b',
    r'\bratio\b',
    r'\btotal\b',
    r'\bsum\b',
    r'\baverage\b',
    r'\bmean\b',
    r'\bmedian\b',
    r'\bcount\b',
    r'\bstatistic\b',
    r'\bhow many\b',
    r'\bhow much\b',
    r'\bquantity\b',
    r'\bamount\b',
]


@dataclass
class ScoreFusionConfig:
    """Configuration for score-based fusion."""
    # Default alpha: weight for dense retrieval (1-alpha for sparse)
    default_alpha: float = 0.65
    # Alpha for numeric/structured queries (favors sparse)
    numeric_alpha: float = 0.35
    # Score normalization method: "minmax" or "zscore"
    normalization: str = "minmax"
    # Minimum score threshold (after normalization) to include a result
    min_score_threshold: float = 0.0
    # Enable query-aware gating
    query_gating: bool = True
    # Custom patterns for numeric query detection
    numeric_patterns: Optional[list[str]] = None


@dataclass
class ScoreFusionResult:
    """Result from score-based fusion."""
    chunk_id: str
    fused_score: float
    dense_score: float
    dense_score_norm: float
    sparse_score: float
    sparse_score_norm: float
    final_rank: int
    alpha_used: float


def detect_numeric_query(query: str, patterns: Optional[list[str]] = None) -> bool:
    """Detect if query is asking for numeric/structured data.

    Args:
        query: Search query
        patterns: Optional custom patterns (uses default if None)

    Returns:
        True if query appears to be numeric/table-oriented
    """
    if patterns is None:
        patterns = NUMERIC_QUERY_PATTERNS

    query_lower = query.lower()

    for pattern in patterns:
        if re.search(pattern, query_lower, re.IGNORECASE):
            return True

    return False


def _normalize_scores_minmax(scores: list[float]) -> list[float]:
    """Normalize scores to [0, 1] range using min-max scaling.

    Returns zeros if all scores are identical or empty.
    """
    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)
    range_score = max_score - min_score

    if range_score == 0:
        # All scores identical - return uniform 0.5
        return [0.5] * len(scores)

    return [(s - min_score) / range_score for s in scores]


def _normalize_scores_zscore(scores: list[float]) -> list[float]:
    """Normalize scores using z-score normalization, then sigmoid to [0, 1].

    Returns 0.5 if all scores are identical or empty.
    """
    if not scores:
        return []

    n = len(scores)
    if n == 1:
        return [0.5]

    mean_score = sum(scores) / n
    variance = sum((s - mean_score) ** 2 for s in scores) / n
    std_score = variance ** 0.5

    if std_score == 0:
        return [0.5] * n

    # Z-score normalization
    z_scores = [(s - mean_score) / std_score for s in scores]

    # Apply sigmoid to map to [0, 1]
    import math
    return [1 / (1 + math.exp(-z)) for z in z_scores]


def score_fusion(
    dense_results: list[Any],
    sparse_results: list[Any],
    config: Optional[ScoreFusionConfig] = None,
    query: Optional[str] = None,
    top_k: int = 10,
) -> list[ScoreFusionResult]:
    """
    Combine dense and sparse results using normalized score fusion.

    Formula: fused_score = alpha * dense_norm + (1 - alpha) * sparse_norm

    Where alpha is determined by query type:
    - Numeric/table queries: alpha = 0.35 (favor sparse/BM25)
    - General queries: alpha = 0.65 (favor dense/semantic)

    Args:
        dense_results: Results from dense retrieval (FAISS)
        sparse_results: Results from sparse retrieval (BM25)
        config: Fusion configuration
        query: Optional query string for gating (uses default alpha if None)
        top_k: Number of final results to return

    Returns:
        List of ScoreFusionResult sorted by fused score
    """
    if config is None:
        config = ScoreFusionConfig()

    # Determine alpha based on query type
    alpha = config.default_alpha
    if config.query_gating and query:
        is_numeric = detect_numeric_query(query, config.numeric_patterns)
        if is_numeric:
            alpha = config.numeric_alpha
            logger.debug(f"Numeric query detected, using alpha={alpha}")

    # Build lookup maps with scores
    dense_map: dict[str, float] = {}
    for result in dense_results:
        dense_map[result.chunk_id] = result.score

    sparse_map: dict[str, float] = {}
    for result in sparse_results:
        sparse_map[result.chunk_id] = result.score

    # Get all unique chunk IDs
    all_ids = set(dense_map.keys()) | set(sparse_map.keys())

    if not all_ids:
        return []

    # Collect scores for normalization
    dense_scores = [dense_map.get(cid, 0.0) for cid in all_ids]
    sparse_scores = [sparse_map.get(cid, 0.0) for cid in all_ids]

    # Normalize scores
    if config.normalization == "zscore":
        dense_norm = _normalize_scores_zscore(dense_scores)
        sparse_norm = _normalize_scores_zscore(sparse_scores)
    else:  # minmax (default)
        dense_norm = _normalize_scores_minmax(dense_scores)
        sparse_norm = _normalize_scores_minmax(sparse_scores)

    # Create ID-to-normalized-score mappings
    id_list = list(all_ids)
    dense_norm_map = {id_list[i]: dense_norm[i] for i in range(len(id_list))}
    sparse_norm_map = {id_list[i]: sparse_norm[i] for i in range(len(id_list))}

    # Calculate fused scores
    scored_results = []
    for chunk_id in all_ids:
        dense_raw = dense_map.get(chunk_id, 0.0)
        sparse_raw = sparse_map.get(chunk_id, 0.0)
        dense_n = dense_norm_map[chunk_id]
        sparse_n = sparse_norm_map[chunk_id]

        fused_score = alpha * dense_n + (1 - alpha) * sparse_n

        if fused_score >= config.min_score_threshold:
            scored_results.append({
                'chunk_id': chunk_id,
                'fused_score': fused_score,
                'dense_score': dense_raw,
                'dense_score_norm': dense_n,
                'sparse_score': sparse_raw,
                'sparse_score_norm': sparse_n,
                'alpha_used': alpha,
            })

    # Sort by fused score descending, then chunk_id for stable tie-breaking
    scored_results.sort(key=lambda x: (-x['fused_score'], x['chunk_id']))

    # Create final results with ranks
    results = []
    for rank, item in enumerate(scored_results[:top_k], 1):
        results.append(ScoreFusionResult(
            chunk_id=item['chunk_id'],
            fused_score=item['fused_score'],
            dense_score=item['dense_score'],
            dense_score_norm=item['dense_score_norm'],
            sparse_score=item['sparse_score'],
            sparse_score_norm=item['sparse_score_norm'],
            final_rank=rank,
            alpha_used=item['alpha_used'],
        ))

    # Log fusion stats
    overlap = len(set(dense_map.keys()) & set(sparse_map.keys()))
    logger.debug(
        f"Score fusion: {len(dense_results)} dense + {len(sparse_results)} sparse "
        f"-> {len(results)} fused (overlap: {overlap}, alpha: {alpha:.2f})"
    )

    return results


def convert_to_fusion_result_format(
    score_results: list[ScoreFusionResult],
) -> list:
    """Convert ScoreFusionResult to FusionResult-compatible format.

    This allows score fusion results to be used with existing evaluation code.
    """
    from .fusion_rrf import FusionResult

    results = []
    for sr in score_results:
        results.append(FusionResult(
            chunk_id=sr.chunk_id,
            rrf_score=sr.fused_score,  # Use fused_score as rrf_score for compatibility
            dense_score=sr.dense_score,
            dense_rank=0,  # Rank not tracked in score fusion
            sparse_score=sr.sparse_score,
            sparse_rank=0,
            final_rank=sr.final_rank,
        ))
    return results
