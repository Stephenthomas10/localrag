"""Tests for RRF (Reciprocal Rank Fusion) hybrid retrieval."""

import pytest
from dataclasses import dataclass


# Mock result classes to simulate FAISS and BM25 results
@dataclass
class MockResult:
    """Mock retrieval result with chunk_id, score, rank."""
    chunk_id: str
    score: float
    rank: int


class TestRRFFusion:
    """Tests for rrf_fusion function."""

    def test_rrf_fuse_promotes_overlap(self):
        """Documents appearing in both lists should rank higher."""
        from src.retrieval.fusion_rrf import rrf_fusion

        # Dense ranks: A (1), B (2), C (3)
        dense_results = [
            MockResult(chunk_id="A", score=0.9, rank=1),
            MockResult(chunk_id="B", score=0.8, rank=2),
            MockResult(chunk_id="C", score=0.7, rank=3),
        ]

        # BM25 ranks: X (1), A (2), Y (3)
        sparse_results = [
            MockResult(chunk_id="X", score=5.0, rank=1),
            MockResult(chunk_id="A", score=4.5, rank=2),
            MockResult(chunk_id="Y", score=4.0, rank=3),
        ]

        fused = rrf_fusion(dense_results, sparse_results, k=60, top_k=5)

        # A appears in both lists -> should be first
        assert fused[0].chunk_id == "A"

        # A's RRF score should be higher than B or X
        a_score = fused[0].rrf_score
        other_scores = [r.rrf_score for r in fused if r.chunk_id != "A"]
        assert all(a_score > s for s in other_scores)

    def test_rrf_fuse_dedup(self):
        """Same chunk appearing in both lists should appear only once in output."""
        from src.retrieval.fusion_rrf import rrf_fusion

        dense_results = [
            MockResult(chunk_id="A", score=0.9, rank=1),
            MockResult(chunk_id="B", score=0.8, rank=2),
        ]

        sparse_results = [
            MockResult(chunk_id="A", score=5.0, rank=1),  # Duplicate
            MockResult(chunk_id="C", score=4.0, rank=2),
        ]

        fused = rrf_fusion(dense_results, sparse_results, k=60, top_k=10)

        # Count occurrences of each chunk_id
        chunk_ids = [r.chunk_id for r in fused]
        assert chunk_ids.count("A") == 1  # A should appear only once
        assert len(chunk_ids) == len(set(chunk_ids))  # All unique

    def test_rrf_fuse_fallback_dense_empty(self):
        """When dense is empty, should return sparse order."""
        from src.retrieval.fusion_rrf import rrf_fusion

        dense_results = []

        sparse_results = [
            MockResult(chunk_id="X", score=5.0, rank=1),
            MockResult(chunk_id="Y", score=4.0, rank=2),
            MockResult(chunk_id="Z", score=3.0, rank=3),
        ]

        fused = rrf_fusion(dense_results, sparse_results, k=60, top_k=3)

        # Should follow sparse order
        assert [r.chunk_id for r in fused] == ["X", "Y", "Z"]

    def test_rrf_fuse_fallback_sparse_empty(self):
        """When sparse is empty, should return dense order."""
        from src.retrieval.fusion_rrf import rrf_fusion

        dense_results = [
            MockResult(chunk_id="A", score=0.9, rank=1),
            MockResult(chunk_id="B", score=0.8, rank=2),
            MockResult(chunk_id="C", score=0.7, rank=3),
        ]

        sparse_results = []

        fused = rrf_fusion(dense_results, sparse_results, k=60, top_k=3)

        # Should follow dense order
        assert [r.chunk_id for r in fused] == ["A", "B", "C"]

    def test_rrf_fuse_both_empty(self):
        """When both are empty, should return empty list."""
        from src.retrieval.fusion_rrf import rrf_fusion

        fused = rrf_fusion([], [], k=60, top_k=10)
        assert fused == []

    def test_rrf_stable_tiebreak_by_chunk_id(self):
        """Equal RRF scores should be broken by chunk_id alphabetically."""
        from src.retrieval.fusion_rrf import rrf_fusion

        # Create results with same ranks -> same RRF scores
        dense_results = [
            MockResult(chunk_id="Z", score=0.9, rank=1),
            MockResult(chunk_id="A", score=0.8, rank=2),
        ]

        sparse_results = [
            MockResult(chunk_id="M", score=5.0, rank=1),
            MockResult(chunk_id="B", score=4.0, rank=2),
        ]

        fused = rrf_fusion(dense_results, sparse_results, k=60, top_k=4)

        # All have same RRF score within their rank groups
        # Rank 1 items (Z, M) should be sorted by chunk_id: M, Z
        # Rank 2 items (A, B) should be sorted by chunk_id: A, B
        chunk_ids = [r.chunk_id for r in fused]

        # First two have rank 1 from one list -> same RRF score
        # Verify stable ordering (by chunk_id) for items with equal scores
        # M and Z both have rank=1 in their respective lists
        # A and B both have rank=2 in their respective lists
        # Since M < Z and A < B alphabetically, ordering should reflect that

        # Score for rank-1 only = 0.5 / (60 + 1) = ~0.00819
        # Score for rank-2 only = 0.5 / (60 + 2) = ~0.00806
        # So all rank-1 items (M, Z) should come before rank-2 items (A, B)
        # Within each group, sorted by chunk_id

        assert chunk_ids[:2] == ["M", "Z"]  # Both have higher score
        assert chunk_ids[2:] == ["A", "B"]  # Both have lower score

    def test_rrf_score_calculation(self):
        """Verify RRF score formula: score = weight / (k + rank)."""
        from src.retrieval.fusion_rrf import rrf_fusion

        dense_results = [
            MockResult(chunk_id="A", score=0.9, rank=1),
        ]
        sparse_results = [
            MockResult(chunk_id="A", score=5.0, rank=3),
        ]

        fused = rrf_fusion(
            dense_results,
            sparse_results,
            k=60,
            dense_weight=0.5,
            sparse_weight=0.5,
            top_k=1,
        )

        # Expected: 0.5/(60+1) + 0.5/(60+3) = 0.5/61 + 0.5/63
        expected = 0.5 / 61 + 0.5 / 63
        assert abs(fused[0].rrf_score - expected) < 1e-10

    def test_rrf_respects_top_k(self):
        """Should return at most top_k results."""
        from src.retrieval.fusion_rrf import rrf_fusion

        dense_results = [MockResult(f"D{i}", 1.0 - i * 0.1, i + 1) for i in range(10)]
        sparse_results = [MockResult(f"S{i}", 5.0 - i * 0.5, i + 1) for i in range(10)]

        fused = rrf_fusion(dense_results, sparse_results, k=60, top_k=5)

        assert len(fused) == 5

    def test_rrf_preserves_original_scores(self):
        """FusionResult should contain original dense/sparse scores."""
        from src.retrieval.fusion_rrf import rrf_fusion

        dense_results = [
            MockResult(chunk_id="A", score=0.95, rank=1),
        ]
        sparse_results = [
            MockResult(chunk_id="A", score=7.5, rank=1),
        ]

        fused = rrf_fusion(dense_results, sparse_results, k=60, top_k=1)

        assert fused[0].dense_score == 0.95
        assert fused[0].sparse_score == 7.5
        assert fused[0].dense_rank == 1
        assert fused[0].sparse_rank == 1


class TestHybridRetriever:
    """Tests for HybridRetriever class."""

    def test_retriever_modes(self):
        """Test that different modes work correctly."""
        from src.retrieval.fusion_rrf import HybridRetriever, FusionResult

        # Create mock indices
        class MockFaiss:
            def search(self, query, top_k):
                return [MockResult("dense_1", 0.9, 1), MockResult("dense_2", 0.8, 2)]

        class MockBM25:
            def search(self, query, top_k):
                return [MockResult("bm25_1", 5.0, 1), MockResult("bm25_2", 4.0, 2)]

        retriever = HybridRetriever(MockFaiss(), MockBM25())

        # Test dense mode
        dense_results = retriever.search("test query", top_k=2, mode="dense")
        assert all(r.chunk_id.startswith("dense") for r in dense_results)

        # Test sparse mode (reset logged flag for clean test)
        retriever._logged_mode = True
        sparse_results = retriever.search("test query", top_k=2, mode="sparse")
        assert all(r.chunk_id.startswith("bm25") for r in sparse_results)

        # Test hybrid mode
        hybrid_results = retriever.search("test query", top_k=4, mode="hybrid")
        chunk_ids = [r.chunk_id for r in hybrid_results]
        assert "dense_1" in chunk_ids or "bm25_1" in chunk_ids

    def test_retriever_fallback_missing_dense(self):
        """When FAISS is None, hybrid should fall back to sparse."""
        from src.retrieval.fusion_rrf import HybridRetriever

        class MockBM25:
            def search(self, query, top_k):
                return [MockResult("bm25_1", 5.0, 1)]

        retriever = HybridRetriever(None, MockBM25())
        retriever._logged_mode = True  # Suppress logging for test

        results = retriever.search("test", top_k=1, mode="hybrid")
        assert len(results) == 1
        assert results[0].chunk_id == "bm25_1"

    def test_retriever_fallback_missing_sparse(self):
        """When BM25 is None, hybrid should fall back to dense."""
        from src.retrieval.fusion_rrf import HybridRetriever

        class MockFaiss:
            def search(self, query, top_k):
                return [MockResult("dense_1", 0.9, 1)]

        retriever = HybridRetriever(MockFaiss(), None)
        retriever._logged_mode = True

        results = retriever.search("test", top_k=1, mode="hybrid")
        assert len(results) == 1
        assert results[0].chunk_id == "dense_1"

    def test_retriever_uses_rrf_candidates(self):
        """Retriever should fetch rrf_candidates, not top_k * 2."""
        from src.retrieval.fusion_rrf import HybridRetriever

        fetch_counts = []

        class MockFaiss:
            def search(self, query, top_k):
                fetch_counts.append(("faiss", top_k))
                return [MockResult(f"d{i}", 1.0 - i * 0.1, i + 1) for i in range(top_k)]

        class MockBM25:
            def search(self, query, top_k):
                fetch_counts.append(("bm25", top_k))
                return [MockResult(f"s{i}", 5.0 - i * 0.5, i + 1) for i in range(top_k)]

        # Set rrf_candidates to 50, request top_k=5
        retriever = HybridRetriever(MockFaiss(), MockBM25(), rrf_candidates=50)
        retriever._logged_mode = True

        results = retriever.search("test", top_k=5, mode="hybrid")

        # Should have fetched 50 (rrf_candidates), not 10 (top_k * 2)
        assert ("faiss", 50) in fetch_counts
        assert ("bm25", 50) in fetch_counts

    def test_retriever_default_params(self):
        """Test default RRF parameters."""
        from src.retrieval.fusion_rrf import HybridRetriever, RRF_K, RRF_CANDIDATES

        retriever = HybridRetriever(None, None)
        assert retriever.rrf_k == RRF_K == 60
        assert retriever.rrf_candidates == RRF_CANDIDATES == 60
