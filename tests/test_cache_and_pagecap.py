"""Tests for cache and page capping functionality."""

import json
import tempfile
from pathlib import Path
import pytest


class TestCacheHash:
    """Tests for file hashing."""

    def test_hash_consistency(self):
        """Test that hashing same file twice produces same hash."""
        from src.ingestion.cache import file_sha256

        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
            f.write(b"Test content for hashing consistency check.")
            temp_path = f.name

        try:
            hash1 = file_sha256(temp_path)
            hash2 = file_sha256(temp_path)

            assert hash1 == hash2, "Same file should produce same hash"
            assert len(hash1) == 64, "SHA256 should be 64 hex chars"
        finally:
            Path(temp_path).unlink()

    def test_different_content_different_hash(self):
        """Test that different content produces different hashes."""
        from src.ingestion.cache import file_sha256

        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f1:
            f1.write(b"Content A")
            path1 = f1.name

        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f2:
            f2.write(b"Content B")
            path2 = f2.name

        try:
            hash1 = file_sha256(path1)
            hash2 = file_sha256(path2)

            assert hash1 != hash2, "Different content should produce different hashes"
        finally:
            Path(path1).unlink()
            Path(path2).unlink()


class TestCacheHit:
    """Tests for cache lookup."""

    def test_cache_hit_found(self, tmp_path):
        """Test that cache hit is found when hash matches."""
        from src.ingestion.cache import file_sha256, get_cached_run_for_pdf, save_run_meta

        # Create a test PDF file
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 test pdf content")

        # Create a cached run with matching hash
        runs_dir = tmp_path / "runs"
        run_folder = runs_dir / "20240101_120000" / "test"
        run_folder.mkdir(parents=True)

        pdf_hash = file_sha256(str(pdf_path))

        save_run_meta(
            run_folder=run_folder,
            pdf_path=pdf_path,
            pdf_sha256=pdf_hash,
            engine="docling",
            config={"test": True},
            page_count=10,
            pages_processed=10,
        )

        # Test cache lookup
        cached = get_cached_run_for_pdf(str(pdf_path), str(runs_dir))

        assert cached is not None, "Should find cached run"
        assert "test" in cached, "Should return correct run folder"

    def test_cache_miss_no_runs(self, tmp_path):
        """Test cache miss when no runs exist."""
        from src.ingestion.cache import get_cached_run_for_pdf

        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 test content")

        runs_dir = tmp_path / "runs"

        cached = get_cached_run_for_pdf(str(pdf_path), str(runs_dir))

        assert cached is None, "Should return None for missing cache"

    def test_cache_miss_wrong_hash(self, tmp_path):
        """Test cache miss when hash doesn't match."""
        from src.ingestion.cache import get_cached_run_for_pdf

        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 test content MODIFIED")

        # Create run with different hash
        runs_dir = tmp_path / "runs"
        run_folder = runs_dir / "20240101_120000" / "test"
        run_folder.mkdir(parents=True)

        meta = {
            "pdf_filename": "test.pdf",
            "pdf_path": str(pdf_path),
            "pdf_sha256": "wrong_hash_value_that_does_not_match",
            "created_at": "2024-01-01T12:00:00",
            "engine": "docling",
            "config": {},
            "page_count": 10,
            "pages_processed": 10,
        }
        (run_folder / "run_meta.json").write_text(json.dumps(meta))

        cached = get_cached_run_for_pdf(str(pdf_path), str(runs_dir))

        assert cached is None, "Should return None for hash mismatch"


class TestPageCapTruncation:
    """Tests for PDF page truncation."""

    @pytest.fixture
    def multi_page_pdf(self, tmp_path):
        """Create a synthetic multi-page PDF."""
        try:
            import fitz  # PyMuPDF
        except ImportError:
            pytest.skip("PyMuPDF not installed")

        pdf_path = tmp_path / "multipage.pdf"

        doc = fitz.open()
        for i in range(10):
            page = doc.new_page()
            text_point = fitz.Point(50, 50)
            page.insert_text(text_point, f"Page {i + 1} content")
        doc.save(str(pdf_path))
        doc.close()

        return pdf_path

    def test_truncate_pdf_reduces_pages(self, multi_page_pdf):
        """Test that truncation reduces page count."""
        from src.ingestion.pdf_utils import truncate_pdf_to_pages, get_pdf_page_count

        original_pages = get_pdf_page_count(multi_page_pdf)
        assert original_pages == 10, "Should have 10 pages"

        truncated_path, pages_kept = truncate_pdf_to_pages(multi_page_pdf, 3)

        try:
            assert pages_kept == 3, "Should keep 3 pages"

            truncated_pages = get_pdf_page_count(truncated_path)
            assert truncated_pages == 3, "Truncated PDF should have 3 pages"
        finally:
            # Clean up truncated file
            if truncated_path != multi_page_pdf and truncated_path.exists():
                truncated_path.unlink()

    def test_truncate_pdf_no_change_if_under_limit(self, multi_page_pdf):
        """Test that truncation doesn't modify if under limit."""
        from src.ingestion.pdf_utils import truncate_pdf_to_pages

        truncated_path, pages_kept = truncate_pdf_to_pages(multi_page_pdf, 50)

        assert truncated_path == multi_page_pdf, "Should return original path"
        assert pages_kept == 10, "Should report all pages"

    def test_truncated_context_cleanup(self, multi_page_pdf):
        """Test that context manager cleans up temp files."""
        from src.ingestion.pdf_utils import truncated_pdf_context

        temp_files_before = set(Path(multi_page_pdf).parent.glob("*truncated*.pdf"))

        with truncated_pdf_context(multi_page_pdf, 3) as (working_pdf, pages, was_truncated):
            assert was_truncated, "Should be truncated"
            assert pages == 3, "Should have 3 pages"
            temp_path = working_pdf

        # Temp file should be cleaned up
        assert not temp_path.exists() or temp_path == multi_page_pdf, "Temp file should be deleted"


class TestQuickConfigDefaults:
    """Tests for quick mode configuration."""

    def test_quick_yaml_has_cache_settings(self):
        """Test that quick.yaml has cache settings."""
        import yaml

        quick_yaml = Path("configs/quick.yaml")
        if not quick_yaml.exists():
            pytest.skip("quick.yaml not found")

        with open(quick_yaml, 'r') as f:
            cfg = yaml.safe_load(f)

        assert "pipeline" in cfg, "Should have pipeline section"
        assert cfg["pipeline"].get("cache_reuse") is True, "Cache should be enabled"

    def test_quick_yaml_has_page_cap(self):
        """Test that quick.yaml has page cap settings."""
        import yaml

        quick_yaml = Path("configs/quick.yaml")
        if not quick_yaml.exists():
            pytest.skip("quick.yaml not found")

        with open(quick_yaml, 'r') as f:
            cfg = yaml.safe_load(f)

        assert "quick" in cfg, "Should have quick section"
        assert "max_pages_per_pdf" in cfg["quick"], "Should have max_pages_per_pdf"
        assert "max_seconds_per_pdf" in cfg["quick"], "Should have max_seconds_per_pdf"

        # Verify defaults
        assert cfg["quick"]["max_pages_per_pdf"] == 25, "Default should be 25 pages"
        assert cfg["quick"]["max_seconds_per_pdf"] == 240, "Default should be 240 seconds"

    def test_default_yaml_cache_disabled(self):
        """Test that default.yaml has cache disabled."""
        import yaml

        default_yaml = Path("configs/default.yaml")
        if not default_yaml.exists():
            pytest.skip("default.yaml not found")

        with open(default_yaml, 'r') as f:
            cfg = yaml.safe_load(f)

        assert "pipeline" in cfg, "Should have pipeline section"
        assert cfg["pipeline"].get("cache_reuse") is False, "Cache should be disabled by default"


class TestPipelineConfigDefaults:
    """Tests for PipelineConfig defaults."""

    def test_pipeline_config_defaults(self):
        """Test PipelineConfig has correct defaults."""
        from src.ingestion.pipeline import PipelineConfig

        config = PipelineConfig()

        assert config.cache_reuse is False, "Cache reuse should be False by default"
        assert config.quick_mode is False, "Quick mode should be False by default"
        assert config.quick_max_pages_per_pdf == 25, "Default max pages should be 25"
        assert config.quick_max_seconds_per_pdf == 240, "Default max seconds should be 240"

    def test_pipeline_config_quick_mode(self):
        """Test PipelineConfig quick mode settings."""
        from src.ingestion.pipeline import PipelineConfig

        config = PipelineConfig(
            quick_mode=True,
            cache_reuse=True,
            quick_max_pages_per_pdf=10,
            quick_max_seconds_per_pdf=120,
        )

        assert config.quick_mode is True
        assert config.cache_reuse is True
        assert config.quick_max_pages_per_pdf == 10
        assert config.quick_max_seconds_per_pdf == 120


class TestRunMeta:
    """Tests for run metadata."""

    def test_save_and_load_run_meta(self, tmp_path):
        """Test saving and loading run metadata."""
        from src.ingestion.cache import save_run_meta, load_run_meta

        run_folder = tmp_path / "test_run"

        save_run_meta(
            run_folder=run_folder,
            pdf_path=Path("/path/to/test.pdf"),
            pdf_sha256="abc123def456",
            engine="docling",
            config={"test": True},
            page_count=50,
            pages_processed=25,
            run_id="test_run_001",
            success=True,
        )

        assert (run_folder / "run_meta.json").exists(), "Should create run_meta.json"

        loaded = load_run_meta(run_folder)

        assert loaded is not None, "Should load metadata"
        assert loaded.pdf_filename == "test.pdf"
        assert loaded.pdf_sha256 == "abc123def456"
        assert loaded.engine == "docling"
        assert loaded.page_count == 50
        assert loaded.pages_processed == 25
        assert loaded.success is True
