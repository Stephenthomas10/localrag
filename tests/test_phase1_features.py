"""Tests for Phase 1 LocalRAG++ improvements.

Tests cover:
1. Deterministic chunk IDs (same input = same IDs)
2. Enhanced BM25 tokenizer (decimals, percentages, camelCase, snake_case, negations)
3. Score fusion with query-aware gating
4. Conditional reranking (skip when confident, two-stage)
"""

import pytest
from dataclasses import dataclass


# =============================================================================
# Mock classes for testing
# =============================================================================

@dataclass
class MockResult:
    """Mock retrieval result for fusion/rerank tests."""
    chunk_id: str
    score: float
    rank: int


# =============================================================================
# Test 1: Deterministic Chunk IDs
# =============================================================================

class TestDeterministicChunkIds:
    """Tests for deterministic chunk ID generation."""

    def test_same_input_yields_same_id(self):
        """Identical inputs should produce identical chunk IDs."""
        from src.ingestion.structure_chunker import generate_chunk_id

        # Generate ID twice with same inputs
        id1 = generate_chunk_id(
            pdf_stem="test_doc",
            pdf_sha256="abc123def456",
            page_span=[1, 2],
            section_path=["Introduction", "Background"],
            text="This is the chunk text content.",
        )
        id2 = generate_chunk_id(
            pdf_stem="test_doc",
            pdf_sha256="abc123def456",
            page_span=[1, 2],
            section_path=["Introduction", "Background"],
            text="This is the chunk text content.",
        )

        assert id1 == id2

    def test_different_text_yields_different_id(self):
        """Different text should produce different chunk IDs."""
        from src.ingestion.structure_chunker import generate_chunk_id

        id1 = generate_chunk_id(
            pdf_stem="test_doc",
            pdf_sha256="abc123def456",
            page_span=[1],
            section_path=["Section"],
            text="Original text content.",
        )
        id2 = generate_chunk_id(
            pdf_stem="test_doc",
            pdf_sha256="abc123def456",
            page_span=[1],
            section_path=["Section"],
            text="Modified text content.",
        )

        assert id1 != id2

    def test_different_page_span_yields_different_id(self):
        """Different page spans should produce different chunk IDs."""
        from src.ingestion.structure_chunker import generate_chunk_id

        id1 = generate_chunk_id(
            pdf_stem="test_doc",
            pdf_sha256="abc123",
            page_span=[1, 2],
            section_path=["Section"],
            text="Same text.",
        )
        id2 = generate_chunk_id(
            pdf_stem="test_doc",
            pdf_sha256="abc123",
            page_span=[3, 4],
            section_path=["Section"],
            text="Same text.",
        )

        assert id1 != id2

    def test_different_section_path_yields_different_id(self):
        """Different section paths should produce different chunk IDs."""
        from src.ingestion.structure_chunker import generate_chunk_id

        id1 = generate_chunk_id(
            pdf_stem="test_doc",
            pdf_sha256="abc123",
            page_span=[1],
            section_path=["Introduction"],
            text="Same text.",
        )
        id2 = generate_chunk_id(
            pdf_stem="test_doc",
            pdf_sha256="abc123",
            page_span=[1],
            section_path=["Conclusion"],
            text="Same text.",
        )

        assert id1 != id2

    def test_page_span_order_normalized(self):
        """Page span should be sorted for consistent hashing."""
        from src.ingestion.structure_chunker import generate_chunk_id

        # [2, 1] should produce same ID as [1, 2]
        id1 = generate_chunk_id(
            pdf_stem="test_doc",
            pdf_sha256="abc123",
            page_span=[2, 1],
            section_path=["Section"],
            text="Text.",
        )
        id2 = generate_chunk_id(
            pdf_stem="test_doc",
            pdf_sha256="abc123",
            page_span=[1, 2],
            section_path=["Section"],
            text="Text.",
        )

        assert id1 == id2

    def test_whitespace_normalized_in_text(self):
        """Whitespace differences in text should not affect chunk ID."""
        from src.ingestion.structure_chunker import generate_chunk_id

        id1 = generate_chunk_id(
            pdf_stem="test_doc",
            pdf_sha256="abc123",
            page_span=[1],
            section_path=["Section"],
            text="Hello   world",  # Multiple spaces
        )
        id2 = generate_chunk_id(
            pdf_stem="test_doc",
            pdf_sha256="abc123",
            page_span=[1],
            section_path=["Section"],
            text="Hello world",  # Single space
        )

        assert id1 == id2

    def test_chunk_id_format(self):
        """Chunk ID should have format: pdf_stem_hash12."""
        from src.ingestion.structure_chunker import generate_chunk_id

        chunk_id = generate_chunk_id(
            pdf_stem="my_document",
            pdf_sha256="abc123",
            page_span=[1],
            section_path=["Section"],
            text="Content.",
        )

        assert chunk_id.startswith("my_document_")
        # Hash part should be 12 hex characters
        hash_part = chunk_id.split("_")[-1]
        assert len(hash_part) == 12
        assert all(c in "0123456789abcdef" for c in hash_part)

    def test_fallback_to_stem_without_sha256(self):
        """Without pdf_sha256, should use stem in hash input."""
        from src.ingestion.structure_chunker import generate_chunk_id

        # Should not raise error
        chunk_id = generate_chunk_id(
            pdf_stem="test_doc",
            pdf_sha256=None,  # No SHA256
            page_span=[1],
            section_path=["Section"],
            text="Content.",
        )

        assert chunk_id.startswith("test_doc_")


class TestChunkDocumentDeterminism:
    """Integration tests for chunk_document determinism."""

    def test_chunk_document_deterministic(self):
        """chunk_document should produce same IDs for same input."""
        from src.ingestion.structure_chunker import chunk_document, ChunkingConfig

        text = """# Introduction

This is the introduction paragraph with important information.

## Background

More details about the background here."""

        config = ChunkingConfig(pdf_sha256="test_hash_123")

        chunks1, _ = chunk_document(text, "test.pdf", config)
        chunks2, _ = chunk_document(text, "test.pdf", config)

        ids1 = [c.chunk_id for c in chunks1]
        ids2 = [c.chunk_id for c in chunks2]

        assert ids1 == ids2


# =============================================================================
# Test 2: Enhanced BM25 Tokenizer
# =============================================================================

class TestEnhancedTokenizer:
    """Tests for enhanced BM25 tokenizer."""

    def test_preserves_decimals(self):
        """Tokenizer should preserve decimal numbers."""
        from src.retrieval.bm25_index import tokenize_enhanced

        tokens = tokenize_enhanced("The rate is 3.14 percent.", preserve_numbers=True)

        assert "3.14" in tokens

    def test_preserves_percentages(self):
        """Tokenizer should preserve percentage values."""
        from src.retrieval.bm25_index import tokenize_enhanced

        tokens = tokenize_enhanced("Growth was 25% this quarter.", preserve_numbers=True)

        assert "25" in tokens or "25%" in tokens

    def test_preserves_currency(self):
        """Tokenizer should preserve currency amounts."""
        from src.retrieval.bm25_index import tokenize_enhanced

        tokens = tokenize_enhanced("The cost is $1,234.56 total.", preserve_numbers=True)

        # Should preserve numeric portion
        assert any("1234" in t or "1,234" in t or "1234.56" in t for t in tokens)

    def test_splits_camel_case(self):
        """Tokenizer should split camelCase identifiers."""
        from src.retrieval.bm25_index import tokenize_enhanced

        tokens = tokenize_enhanced("The getUserData function returns data.", split_camel_case=True)

        assert "get" in tokens
        assert "user" in tokens
        assert "data" in tokens

    def test_splits_snake_case(self):
        """Tokenizer should split snake_case identifiers."""
        from src.retrieval.bm25_index import tokenize_enhanced

        tokens = tokenize_enhanced("Call get_user_data to retrieve.", split_snake_case=True)

        assert "get" in tokens
        assert "user" in tokens
        assert "data" in tokens

    def test_preserves_negations_with_stopword_removal(self):
        """Negations should be preserved even when removing stopwords."""
        from src.retrieval.bm25_index import tokenize_enhanced

        tokens = tokenize_enhanced(
            "This is not valid and never works.",
            remove_stopwords=True,
        )

        assert "not" in tokens
        assert "never" in tokens

    def test_no_negations_without_stopword_removal(self):
        """Without stopword removal, negations are just regular words."""
        from src.retrieval.bm25_index import tokenize_enhanced

        tokens = tokenize_enhanced(
            "This is not a valid test.",
            remove_stopwords=False,
        )

        assert "not" in tokens
        assert "this" in tokens  # Not removed

    def test_light_stemming(self):
        """Light stemming should reduce simple suffixes."""
        from src.retrieval.bm25_index import tokenize_enhanced

        tokens = tokenize_enhanced(
            "running tests testing",
            light_stemming=True,
        )

        # Should reduce to base forms
        assert "run" in tokens or "running" in tokens
        assert "test" in tokens

    def test_combined_features(self):
        """All features should work together."""
        from src.retrieval.bm25_index import tokenize_enhanced

        text = "getUserValue returns 3.14 but not getUserData at 25%"
        tokens = tokenize_enhanced(
            text,
            split_camel_case=True,
            split_snake_case=True,
            preserve_numbers=True,
            remove_stopwords=True,
        )

        # CamelCase split
        assert "get" in tokens
        assert "user" in tokens
        assert "value" in tokens
        # Numbers preserved (percentages kept as whole tokens like "25%")
        assert "3.14" in tokens
        assert "25%" in tokens
        # Negation preserved
        assert "not" in tokens

    def test_empty_string(self):
        """Empty string should return empty list."""
        from src.retrieval.bm25_index import tokenize_enhanced

        tokens = tokenize_enhanced("")
        assert tokens == []

    def test_only_stopwords(self):
        """String with only stopwords should return empty when removing."""
        from src.retrieval.bm25_index import tokenize_enhanced

        tokens = tokenize_enhanced("the a an is are", remove_stopwords=True)
        assert tokens == []

    def test_deterministic_output(self):
        """Same input should always produce same output."""
        from src.retrieval.bm25_index import tokenize_enhanced

        text = "CamelCase and snake_case with 123.45"
        tokens1 = tokenize_enhanced(text, split_camel_case=True, split_snake_case=True)
        tokens2 = tokenize_enhanced(text, split_camel_case=True, split_snake_case=True)

        assert tokens1 == tokens2


# =============================================================================
# Test 3: Score Fusion with Query Gating
# =============================================================================

class TestScoreFusion:
    """Tests for normalized score fusion."""

    def test_score_fusion_basic(self):
        """Basic score fusion should combine results."""
        from src.retrieval.fusion_score import score_fusion, ScoreFusionConfig

        dense = [
            MockResult("A", 0.9, 1),
            MockResult("B", 0.7, 2),
        ]
        sparse = [
            MockResult("A", 5.0, 1),
            MockResult("C", 4.0, 2),
        ]

        config = ScoreFusionConfig(query_gating=False)
        results = score_fusion(dense, sparse, config=config, top_k=3)

        # A appears in both, should rank high
        assert results[0].chunk_id == "A"
        assert len(results) == 3

    def test_score_fusion_deterministic_ordering(self):
        """Score fusion should produce deterministic ordering."""
        from src.retrieval.fusion_score import score_fusion, ScoreFusionConfig

        dense = [MockResult("A", 0.9, 1), MockResult("B", 0.8, 2)]
        sparse = [MockResult("C", 5.0, 1), MockResult("D", 4.0, 2)]

        config = ScoreFusionConfig(query_gating=False)

        results1 = score_fusion(dense, sparse, config=config, top_k=4)
        results2 = score_fusion(dense, sparse, config=config, top_k=4)

        ids1 = [r.chunk_id for r in results1]
        ids2 = [r.chunk_id for r in results2]

        assert ids1 == ids2

    def test_query_gating_detects_numeric(self):
        """Query gating should detect numeric queries."""
        from src.retrieval.fusion_score import detect_numeric_query

        # Numeric queries
        assert detect_numeric_query("What is the total value?")
        assert detect_numeric_query("Show me the table data")
        assert detect_numeric_query("The rate is 3.14")
        assert detect_numeric_query("How many items?")
        assert detect_numeric_query("Sum of all values")
        assert detect_numeric_query("What is 25%?")
        assert detect_numeric_query("Show the $100 item")

        # Non-numeric queries
        assert not detect_numeric_query("What is the introduction about?")
        assert not detect_numeric_query("Describe the methodology")
        assert not detect_numeric_query("Who wrote this paper?")

    def test_query_gating_alpha_selection(self):
        """Query gating should choose appropriate alpha."""
        from src.retrieval.fusion_score import score_fusion, ScoreFusionConfig

        dense = [MockResult("A", 0.9, 1)]
        sparse = [MockResult("A", 5.0, 1)]

        config = ScoreFusionConfig(
            default_alpha=0.65,
            numeric_alpha=0.35,
            query_gating=True,
        )

        # Non-numeric query should use default alpha
        results_general = score_fusion(
            dense, sparse,
            config=config,
            query="What is the introduction about?",
            top_k=1,
        )
        assert results_general[0].alpha_used == 0.65

        # Numeric query should use numeric alpha
        results_numeric = score_fusion(
            dense, sparse,
            config=config,
            query="What is the total count in the table?",
            top_k=1,
        )
        assert results_numeric[0].alpha_used == 0.35

    def test_score_fusion_empty_inputs(self):
        """Score fusion should handle empty inputs gracefully."""
        from src.retrieval.fusion_score import score_fusion

        assert score_fusion([], [], top_k=10) == []
        assert score_fusion([MockResult("A", 0.9, 1)], [], top_k=10) != []
        assert score_fusion([], [MockResult("A", 5.0, 1)], top_k=10) != []

    def test_minmax_normalization(self):
        """Min-max normalization should scale scores to [0, 1]."""
        from src.retrieval.fusion_score import _normalize_scores_minmax

        scores = [0.0, 0.5, 1.0]
        normalized = _normalize_scores_minmax(scores)

        assert normalized[0] == 0.0
        assert normalized[1] == 0.5
        assert normalized[2] == 1.0

    def test_minmax_same_scores(self):
        """Min-max with identical scores should return 0.5."""
        from src.retrieval.fusion_score import _normalize_scores_minmax

        scores = [0.5, 0.5, 0.5]
        normalized = _normalize_scores_minmax(scores)

        assert all(n == 0.5 for n in normalized)


# =============================================================================
# Test 4: Conditional Reranking
# =============================================================================

class TestConditionalReranking:
    """Tests for conditional reranking (skip when confident)."""

    def test_should_skip_when_top1_agrees(self):
        """Should skip reranking when dense and sparse agree on top-1 with margin."""
        from src.retrieval.rerank import check_should_rerank, ConditionalRerankConfig

        # High margin: 0.95 vs 0.6 = ~37% relative margin
        dense = [MockResult("A", 0.95, 1), MockResult("B", 0.6, 2)]
        # High margin: 8.0 vs 5.0 = ~38% relative margin
        sparse = [MockResult("A", 8.0, 1), MockResult("C", 5.0, 2)]

        config = ConditionalRerankConfig(
            skip_when_top1_agrees=True,
            skip_margin_threshold=0.1,
        )

        decision = check_should_rerank(dense, sparse, config)

        # should_rerank=False means skip reranking
        assert decision.should_rerank is False
        assert "top1 agrees" in decision.reason

    def test_should_rerank_when_top1_differs(self):
        """Should rerank when dense and sparse disagree on top-1."""
        from src.retrieval.rerank import check_should_rerank, ConditionalRerankConfig

        dense = [MockResult("A", 0.9, 1), MockResult("B", 0.8, 2)]
        sparse = [MockResult("X", 8.0, 1), MockResult("Y", 7.0, 2)]

        config = ConditionalRerankConfig(skip_when_top1_agrees=True)

        decision = check_should_rerank(dense, sparse, config)

        # should_rerank=True means do reranking
        assert decision.should_rerank is True

    def test_should_rerank_when_margin_low(self):
        """Should rerank when margin is below threshold even if top-1 agrees."""
        from src.retrieval.rerank import check_should_rerank, ConditionalRerankConfig

        # Top-1 agrees but margin is too small
        # Dense: 0.9 vs 0.88 = ~2% relative margin
        # Sparse: 8.0 vs 7.9 = ~1.25% relative margin
        dense = [MockResult("A", 0.9, 1), MockResult("B", 0.88, 2)]
        sparse = [MockResult("A", 8.0, 1), MockResult("C", 7.9, 2)]

        config = ConditionalRerankConfig(
            skip_when_top1_agrees=True,
            skip_margin_threshold=0.15,  # Require 15% margin
        )

        decision = check_should_rerank(dense, sparse, config)

        # Margin too low, should rerank (not skip)
        assert decision.should_rerank is True

    def test_skip_disabled(self):
        """Should never skip when skip_when_top1_agrees is False."""
        from src.retrieval.rerank import check_should_rerank, ConditionalRerankConfig

        dense = [MockResult("A", 0.95, 1), MockResult("B", 0.5, 2)]
        sparse = [MockResult("A", 8.0, 1), MockResult("C", 4.0, 2)]

        config = ConditionalRerankConfig(skip_when_top1_agrees=False)

        decision = check_should_rerank(dense, sparse, config)

        # Should always rerank when disabled
        assert decision.should_rerank is True

    def test_empty_results_do_not_crash(self):
        """Empty results should be handled gracefully."""
        from src.retrieval.rerank import check_should_rerank, ConditionalRerankConfig

        config = ConditionalRerankConfig()

        # Should not raise, should default to reranking
        decision = check_should_rerank([], [], config)
        assert decision.should_rerank is True

        decision = check_should_rerank([MockResult("A", 0.9, 1)], [], config)
        assert decision.should_rerank is True


class TestTwoStageReranking:
    """Tests for two-stage reranking."""

    def test_two_stage_reduces_candidates(self):
        """Two-stage should apply cross-encoder only to top-N candidates."""
        from src.retrieval.rerank import two_stage_rerank, ConditionalRerankConfig

        # Create 30 candidates as dicts (as expected by the function)
        candidates = [
            {'chunk_id': f"chunk_{i}", 'score': 1.0 - i * 0.01, 'rank': i + 1}
            for i in range(30)
        ]
        chunk_lookup = {
            f"chunk_{i}": {'text': f"Text content for chunk {i}", 'text_rerank': None}
            for i in range(30)
        }

        # Track how many pairs were scored
        scored_pairs_count = 0

        def mock_scorer(query, texts):
            nonlocal scored_pairs_count
            scored_pairs_count = len(texts)
            # Return ascending scores
            return [i * 0.1 for i in range(len(texts))]

        config = ConditionalRerankConfig(
            two_stage_enabled=True,
            two_stage_top_n=10,  # Only rerank top 10
        )

        results, was_reranked = two_stage_rerank(
            query="test query",
            candidates=candidates,
            chunk_lookup=chunk_lookup,
            config=config,
            top_k=5,
            scorer=mock_scorer,
        )

        # Should have been reranked
        assert was_reranked is True
        # Scorer should have received only 10 texts (top_n from config)
        assert scored_pairs_count == 10
        # Should return at most top_k results
        assert len(results) <= 5


class TestTextRerankField:
    """Tests for text_rerank field usage."""

    def test_table_to_sentences(self):
        """Table content should be converted to sentences for reranking."""
        from src.ingestion.structure_chunker import _table_to_sentences

        table_text = """| Name | Value |
|------|-------|
| Alpha | 100 |
| Beta | 200 |"""

        result = _table_to_sentences(table_text)

        # Should contain column-value pairs
        assert "Name" in result
        assert "Alpha" in result
        assert "100" in result
        assert "Beta" in result
        assert "200" in result

    def test_table_to_sentences_empty(self):
        """Empty table should return empty string."""
        from src.ingestion.structure_chunker import _table_to_sentences

        result = _table_to_sentences("")
        assert result == ""

    def test_table_to_sentences_header_only(self):
        """Table with only header should handle gracefully."""
        from src.ingestion.structure_chunker import _table_to_sentences

        table_text = """| Col1 | Col2 |
|------|------|"""

        result = _table_to_sentences(table_text)
        # Should not crash, may return empty or minimal content
        assert isinstance(result, str)


# =============================================================================
# Integration Tests
# =============================================================================

class TestPhase1Integration:
    """Integration tests for Phase 1 features working together."""

    def test_chunker_generates_text_rerank_for_tables(self):
        """chunk_document should generate text_rerank for table chunks."""
        from src.ingestion.structure_chunker import chunk_document, ChunkingConfig, ChunkType

        text = """# Data Section

| Product | Price |
|---------|-------|
| Widget  | $10   |
| Gadget  | $20   |

Some text after the table."""

        config = ChunkingConfig(preserve_tables=True)
        chunks, _ = chunk_document(text, "test.pdf", config)

        table_chunks = [c for c in chunks if c.chunk_type == ChunkType.TABLE]

        # Table chunks should have text_rerank populated
        for chunk in table_chunks:
            assert chunk.text_rerank is not None
            assert len(chunk.text_rerank) > 0
            # text_rerank should be different from original table format
            assert chunk.text_rerank != chunk.text

    def test_paragraph_chunks_include_section_context(self):
        """Paragraph chunks should have section context in text_rerank."""
        from src.ingestion.structure_chunker import chunk_document, ChunkingConfig, ChunkType

        text = """# Introduction

## Background

This paragraph discusses the background information."""

        config = ChunkingConfig(preserve_headings=True)
        chunks, _ = chunk_document(text, "test.pdf", config)

        para_chunks = [c for c in chunks if c.chunk_type == ChunkType.PARAGRAPH]

        # Paragraph chunks with section path should have text_rerank
        for chunk in para_chunks:
            if chunk.section_path:
                assert chunk.text_rerank is not None
                # text_rerank should include section info
                for section in chunk.section_path:
                    # Section name should appear in text_rerank
                    assert section.lstrip('#').strip() in chunk.text_rerank or chunk.text in chunk.text_rerank
