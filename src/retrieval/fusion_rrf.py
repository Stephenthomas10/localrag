"""Reciprocal Rank Fusion for hybrid retrieval."""

from typing import Any
from dataclasses import dataclass
from loguru import logger


# Default RRF parameters
RRF_K = 60  # RRF smoothing constant
RRF_CANDIDATES = 60  # Candidates to fetch from each retriever


@dataclass
class FusionResult:
    """Fused retrieval result."""
    chunk_id: str
    rrf_score: float
    dense_score: float
    dense_rank: int
    sparse_score: float
    sparse_rank: int
    final_rank: int


def rrf_fusion(
    dense_results: list[Any],
    sparse_results: list[Any],
    k: int = 60,
    dense_weight: float = 0.5,
    sparse_weight: float = 0.5,
    top_k: int = 10,
) -> list[FusionResult]:
    """
    Combine dense and sparse results using Reciprocal Rank Fusion.

    RRF formula: score = sum(weight / (k + rank)) for each result list

    Args:
        dense_results: Results from dense retrieval (FAISS)
        sparse_results: Results from sparse retrieval (BM25)
        k: RRF constant (default 60)
        dense_weight: Weight for dense results
        sparse_weight: Weight for sparse results
        top_k: Number of final results to return

    Returns:
        List of FusionResult sorted by RRF score
    """
    # Build lookup maps
    dense_map: dict[str, tuple[float, int]] = {}
    for result in dense_results:
        chunk_id = result.chunk_id
        dense_map[chunk_id] = (result.score, result.rank)

    sparse_map: dict[str, tuple[float, int]] = {}
    for result in sparse_results:
        chunk_id = result.chunk_id
        sparse_map[chunk_id] = (result.score, result.rank)

    # Get all unique chunk IDs
    all_ids = set(dense_map.keys()) | set(sparse_map.keys())

    # Calculate RRF scores
    scored_results = []

    for chunk_id in all_ids:
        dense_score, dense_rank = dense_map.get(chunk_id, (0.0, 9999))
        sparse_score, sparse_rank = sparse_map.get(chunk_id, (0.0, 9999))

        # RRF score calculation
        rrf_score = 0.0
        if chunk_id in dense_map:
            rrf_score += dense_weight / (k + dense_rank)
        if chunk_id in sparse_map:
            rrf_score += sparse_weight / (k + sparse_rank)

        scored_results.append({
            'chunk_id': chunk_id,
            'rrf_score': rrf_score,
            'dense_score': dense_score,
            'dense_rank': dense_rank,
            'sparse_score': sparse_score,
            'sparse_rank': sparse_rank,
        })

    # Sort by RRF score descending, then chunk_id ascending for stable tie-breaking
    scored_results.sort(key=lambda x: (-x['rrf_score'], x['chunk_id']))

    # Create final results
    results = []
    for rank, item in enumerate(scored_results[:top_k], 1):
        results.append(FusionResult(
            chunk_id=item['chunk_id'],
            rrf_score=item['rrf_score'],
            dense_score=item['dense_score'],
            dense_rank=item['dense_rank'],
            sparse_score=item['sparse_score'],
            sparse_rank=item['sparse_rank'],
            final_rank=rank,
        ))

    # Count overlapping docs
    overlap = len(set(dense_map.keys()) & set(sparse_map.keys()))
    logger.debug(
        f"RRF fusion: {len(dense_results)} dense + {len(sparse_results)} sparse "
        f"-> {len(results)} fused (overlap: {overlap}, rrf_k: {k})"
    )

    return results


def dense_only(
    dense_results: list[Any],
    top_k: int = 10,
) -> list[FusionResult]:
    """
    Convert dense-only results to FusionResult format.
    """
    results = []
    for rank, result in enumerate(dense_results[:top_k], 1):
        results.append(FusionResult(
            chunk_id=result.chunk_id,
            rrf_score=result.score,
            dense_score=result.score,
            dense_rank=result.rank,
            sparse_score=0.0,
            sparse_rank=9999,
            final_rank=rank,
        ))
    return results


def sparse_only(
    sparse_results: list[Any],
    top_k: int = 10,
) -> list[FusionResult]:
    """
    Convert sparse-only results to FusionResult format.
    """
    results = []
    for rank, result in enumerate(sparse_results[:top_k], 1):
        results.append(FusionResult(
            chunk_id=result.chunk_id,
            rrf_score=result.score,
            dense_score=0.0,
            dense_rank=9999,
            sparse_score=result.score,
            sparse_rank=result.rank,
            final_rank=rank,
        ))
    return results


class HybridRetriever:
    """
    Hybrid retriever combining dense and sparse search with RRF or score fusion.
    """

    def __init__(
        self,
        faiss_index,
        bm25_index,
        rrf_k: int = RRF_K,
        rrf_candidates: int = RRF_CANDIDATES,
        dense_weight: float = 0.5,
        sparse_weight: float = 0.5,
        # Phase 1: Score fusion options
        fusion_mode: str = "rrf",  # "rrf" or "score"
        score_fusion_alpha: float = 0.65,  # Default alpha for score fusion
        score_fusion_numeric_alpha: float = 0.35,  # Alpha for numeric queries
        score_fusion_query_gating: bool = True,  # Enable query-aware gating
    ):
        self.faiss = faiss_index
        self.bm25 = bm25_index
        self.rrf_k = rrf_k
        self.rrf_candidates = rrf_candidates
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self._logged_mode = False  # Log mode only once per session
        # Phase 1: Score fusion config
        self.fusion_mode = fusion_mode
        self.score_fusion_alpha = score_fusion_alpha
        self.score_fusion_numeric_alpha = score_fusion_numeric_alpha
        self.score_fusion_query_gating = score_fusion_query_gating

    def search(
        self,
        query: str,
        top_k: int = 10,
        mode: str = "hybrid",
    ) -> list[FusionResult]:
        """
        Search using specified mode.

        Args:
            query: Search query
            top_k: Number of results
            mode: "hybrid", "dense", or "sparse"

        Returns:
            List of FusionResult
        """
        # Log retrieval mode on first call
        if not self._logged_mode:
            if mode == "hybrid":
                fusion_str = f"fusion_mode: {self.fusion_mode}"
                if self.fusion_mode == "score":
                    fusion_str += f", alpha: {self.score_fusion_alpha}, gating: {self.score_fusion_query_gating}"
                else:
                    fusion_str += f", rrf_k: {self.rrf_k}"
                logger.info(
                    f"Retrieval mode: hybrid ({fusion_str}), candidates: {self.rrf_candidates}"
                )
            else:
                logger.info(f"Retrieval mode: {mode}")
            self._logged_mode = True

        if mode == "dense":
            if self.faiss is None:
                logger.warning("Dense index not available, returning empty results")
                return []
            dense_results = self.faiss.search(query, top_k)
            return dense_only(dense_results, top_k)

        elif mode == "sparse":
            if self.bm25 is None:
                logger.warning("Sparse index not available, returning empty results")
                return []
            sparse_results = self.bm25.search(query, top_k)
            return sparse_only(sparse_results, top_k)

        else:  # hybrid
            # Fetch candidates for fusion (use rrf_candidates, not top_k * 2)
            fetch_k = max(self.rrf_candidates, top_k)

            # Get results from both retrievers, handling missing indices
            dense_results = []
            sparse_results = []

            if self.faiss is not None:
                dense_results = self.faiss.search(query, fetch_k)
            if self.bm25 is not None:
                sparse_results = self.bm25.search(query, fetch_k)

            # Fallback: if one retriever returned nothing, use the other
            if not dense_results and sparse_results:
                logger.debug("Dense results empty, falling back to sparse only")
                return sparse_only(sparse_results, top_k)
            if not sparse_results and dense_results:
                logger.debug("Sparse results empty, falling back to dense only")
                return dense_only(dense_results, top_k)
            if not dense_results and not sparse_results:
                logger.warning("Both retrievers returned empty results")
                return []

            # Phase 1: Use score fusion if configured
            if self.fusion_mode == "score":
                from .fusion_score import score_fusion, ScoreFusionConfig, convert_to_fusion_result_format

                score_config = ScoreFusionConfig(
                    default_alpha=self.score_fusion_alpha,
                    numeric_alpha=self.score_fusion_numeric_alpha,
                    query_gating=self.score_fusion_query_gating,
                )
                score_results = score_fusion(
                    dense_results,
                    sparse_results,
                    config=score_config,
                    query=query,
                    top_k=top_k,
                )
                return convert_to_fusion_result_format(score_results)

            # Default: RRF fusion
            return rrf_fusion(
                dense_results,
                sparse_results,
                k=self.rrf_k,
                dense_weight=self.dense_weight,
                sparse_weight=self.sparse_weight,
                top_k=top_k,
            )

    def get_raw_results(
        self,
        query: str,
        top_k: int = 10,
    ) -> tuple[list, list]:
        """Get raw dense and sparse results for conditional reranking.

        Returns:
            Tuple of (dense_results, sparse_results)
        """
        dense_results = []
        sparse_results = []

        if self.faiss is not None:
            dense_results = self.faiss.search(query, top_k)
        if self.bm25 is not None:
            sparse_results = self.bm25.search(query, top_k)

        return dense_results, sparse_results
