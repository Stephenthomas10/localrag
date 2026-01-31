"""Tests for index fingerprinting and caching."""

import pytest
from pathlib import Path
import tempfile
import json


class TestIndexFingerprint:
    """Tests for index fingerprint computation."""

    def test_fingerprint_deterministic(self):
        """Same chunks + config should produce same fingerprint."""
        from src.retrieval.index_build import compute_index_fingerprint, IndexConfig

        chunks = [
            {'chunk_id': 'a', 'text': 'hello'},
            {'chunk_id': 'b', 'text': 'world'},
        ]
        config = IndexConfig()

        fp1 = compute_index_fingerprint(chunks, config)
        fp2 = compute_index_fingerprint(chunks, config)

        assert fp1 == fp2

    def test_fingerprint_changes_with_chunks(self):
        """Adding or removing chunks should change fingerprint."""
        from src.retrieval.index_build import compute_index_fingerprint, IndexConfig

        chunks1 = [
            {'chunk_id': 'a', 'text': 'hello'},
            {'chunk_id': 'b', 'text': 'world'},
        ]
        chunks2 = [
            {'chunk_id': 'a', 'text': 'hello'},
            {'chunk_id': 'b', 'text': 'world'},
            {'chunk_id': 'c', 'text': 'new'},
        ]
        config = IndexConfig()

        fp1 = compute_index_fingerprint(chunks1, config)
        fp2 = compute_index_fingerprint(chunks2, config)

        assert fp1 != fp2

    def test_fingerprint_changes_with_model(self):
        """Different embedding model should change fingerprint."""
        from src.retrieval.index_build import compute_index_fingerprint, IndexConfig

        chunks = [{'chunk_id': 'a', 'text': 'hello'}]

        config1 = IndexConfig(embedding_model="model-a")
        config2 = IndexConfig(embedding_model="model-b")

        fp1 = compute_index_fingerprint(chunks, config1)
        fp2 = compute_index_fingerprint(chunks, config2)

        assert fp1 != fp2

    def test_fingerprint_ignores_chunk_order(self):
        """Chunk order shouldn't affect fingerprint (sorted by chunk_id)."""
        from src.retrieval.index_build import compute_index_fingerprint, IndexConfig

        chunks1 = [
            {'chunk_id': 'a', 'text': 'hello'},
            {'chunk_id': 'b', 'text': 'world'},
        ]
        chunks2 = [
            {'chunk_id': 'b', 'text': 'world'},
            {'chunk_id': 'a', 'text': 'hello'},
        ]
        config = IndexConfig()

        fp1 = compute_index_fingerprint(chunks1, config)
        fp2 = compute_index_fingerprint(chunks2, config)

        assert fp1 == fp2


class TestFingerprintStorage:
    """Tests for fingerprint save/load."""

    def test_save_and_load_fingerprint(self):
        """Fingerprint should round-trip through save/load."""
        from src.retrieval.index_build import save_fingerprint, load_fingerprint

        with tempfile.TemporaryDirectory() as tmpdir:
            index_dir = Path(tmpdir)
            fingerprint = "abc123_def456"

            save_fingerprint(index_dir, fingerprint)
            loaded = load_fingerprint(index_dir)

            assert loaded == fingerprint

    def test_load_missing_fingerprint(self):
        """Loading from empty dir should return None."""
        from src.retrieval.index_build import load_fingerprint

        with tempfile.TemporaryDirectory() as tmpdir:
            index_dir = Path(tmpdir)
            loaded = load_fingerprint(index_dir)

            assert loaded is None


class TestIndexCacheReuse:
    """Tests for index cache reuse behavior."""

    def test_force_rebuild_bypasses_cache(self):
        """force_rebuild=True should rebuild even with matching fingerprint."""
        from src.retrieval.index_build import (
            build_indices,
            IndexConfig,
            save_fingerprint,
            compute_index_fingerprint,
        )

        chunks = [
            {'chunk_id': 'test1', 'text': 'Hello world'},
            {'chunk_id': 'test2', 'text': 'Test document'},
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            index_dir = Path(tmpdir) / "indices"
            index_dir.mkdir(parents=True)

            config = IndexConfig(dense_enabled=False)  # Skip FAISS for speed

            # Pre-save a matching fingerprint
            fp = compute_index_fingerprint(chunks, config)
            save_fingerprint(index_dir, fp)

            # Build with force_rebuild=True
            result = build_indices(
                chunks,
                index_dir,
                config,
                show_budget=False,
                force_rebuild=True,
            )

            # Should have built (not loaded from cache)
            assert result.bm25_index is not None
            assert result.bm25_build_time > 0  # Actually built, not loaded
