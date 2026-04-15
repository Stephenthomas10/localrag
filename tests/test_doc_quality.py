"""Tests for OCR-aware document quality detection module."""

import json
import tempfile
from pathlib import Path

import pytest

from src.ingestion.doc_quality import (
    PageQualityFeatures,
    DocumentQualitySummary,
    analyze_page_text,
    classify_page_quality,
    summarize_document_quality,
    write_quality_outputs,
    is_ingestion_related_failure,
    get_chunk_page_quality,
)


# ---------------------------------------------------------------------------
# Test data: representative page texts
# ---------------------------------------------------------------------------

CLEAN_DIGITAL_TEXT = (
    "This paper presents a novel approach to retrieval-augmented generation "
    "for enterprise document collections. We demonstrate that hybrid retrieval "
    "combining dense and sparse methods significantly outperforms single-mode "
    "baselines across multiple evaluation metrics. Our system, LocalRAG++, "
    "achieves state-of-the-art results on the private document benchmark while "
    "maintaining fully offline operation suitable for air-gapped environments.\n\n"
    "Section 2 describes the architecture. Section 3 presents experimental "
    "results. Section 4 discusses related work and Section 5 concludes.\n\n"
    "The key contributions of this work are threefold: (1) a layout-aware "
    "ingestion pipeline that preserves document structure, (2) a confidence-based "
    "OCR trigger that avoids unnecessary processing, and (3) a comprehensive "
    "evaluation framework with cold-start accounting."
)

NOISY_GARBLED_TEXT = (
    "T#h!s p@per pr£s€nts a n0v3l @ppro@ch... |||\\\\/// "
    "~~~~~```{{{}}}} @@@@@ !!!! $$$$$ %%%%%%\n"
    "a a a b b c | | | # # # $ $ $ % % %\n"
    "R3tr!3v@l @ugm3nt3d g3n3r@t!0n f0r 3nt3rpr!s3\n"
    "|||{}{}{}|||| ~`~`~` @@## %%^^ &&** (()) \n"
    "aaaaaaaaaa bbbbbbbbb ccccccccc ddddddddd\n"
    "x y z 1 2 3 @ # $ % ^ & * ( ) _ + = { } | \\ ~\n"
    "Some garbled text with lots of OCR artifacts and noise..."
)

LOW_TEXT_PAGE = "Page 42\n\n\n"

EMPTY_PAGE = ""

LIKELY_SCANNED_TEXT = "  .  .  . "

TABLE_HEAVY_TEXT = (
    "Revenue Summary 2025\n"
    "| Quarter | Revenue ($M) | Growth (%) |\n"
    "|---------|-------------|------------|\n"
    "| Q1 2025 | 1,234.5     | 12.3       |\n"
    "| Q2 2025 | 1,456.7     | 18.0       |\n"
    "| Q3 2025 | 1,678.9     | 15.2       |\n"
    "| Q4 2025 | 1,890.1     | 12.6       |\n\n"
    "Total annual revenue reached 6,260.2 million dollars, "
    "representing a 14.5% year-over-year increase driven by "
    "strong performance across all business segments."
)


# ---------------------------------------------------------------------------
# Page-level feature extraction tests
# ---------------------------------------------------------------------------

class TestAnalyzePageText:
    """Tests for analyze_page_text feature extraction."""

    def test_clean_digital_page(self):
        f = analyze_page_text(CLEAN_DIGITAL_TEXT, page_number=1, source_pdf="test.pdf")
        assert f.page_number == 1
        assert f.source_pdf == "test.pdf"
        assert f.extracted_char_count > 300
        assert f.token_count > 50
        assert f.alpha_ratio > 0.5
        assert f.whitespace_ratio > 0.05
        assert not f.near_empty
        assert not f.low_text
        assert not f.noisy_text
        assert f.avg_token_length > 3

    def test_noisy_page(self):
        f = analyze_page_text(NOISY_GARBLED_TEXT, page_number=2, source_pdf="test.pdf")
        assert f.noisy_text is True
        # Should have high suspicious symbol ratio or short token ratio
        assert (
            f.suspicious_symbol_ratio > 0.01
            or f.very_short_token_ratio > 0.3
            or f.repeated_char_runs > 3
        )

    def test_low_text_page(self):
        f = analyze_page_text(LOW_TEXT_PAGE, page_number=42, source_pdf="test.pdf")
        assert f.low_text is True
        assert f.extracted_char_count < 100

    def test_empty_page(self):
        f = analyze_page_text(EMPTY_PAGE, page_number=1, source_pdf="test.pdf")
        assert f.near_empty is True
        assert f.low_text is True
        assert f.extracted_char_count == 0

    def test_near_empty_page(self):
        f = analyze_page_text(LIKELY_SCANNED_TEXT, page_number=5, source_pdf="scan.pdf")
        assert f.near_empty is True

    def test_table_heavy_page(self):
        f = analyze_page_text(TABLE_HEAVY_TEXT, page_number=10, source_pdf="report.pdf")
        assert f.extracted_char_count > 200
        assert f.token_count > 20
        assert not f.near_empty
        assert not f.low_text

    def test_entropy_proxy_nonzero_for_real_text(self):
        f = analyze_page_text(CLEAN_DIGITAL_TEXT)
        assert f.entropy_proxy > 0.2

    def test_unique_token_ratio_for_clean_text(self):
        f = analyze_page_text(CLEAN_DIGITAL_TEXT)
        assert f.unique_token_ratio > 0.4  # real text has decent vocabulary diversity

    def test_repeated_text_has_low_unique_ratio(self):
        repeated = "hello world " * 100
        f = analyze_page_text(repeated)
        assert f.unique_token_ratio < 0.1


# ---------------------------------------------------------------------------
# Page-level classification tests
# ---------------------------------------------------------------------------

class TestClassifyPageQuality:
    """Tests for classify_page_quality."""

    def test_clean_page_classified_as_digital_clean(self):
        f = analyze_page_text(CLEAN_DIGITAL_TEXT)
        classify_page_quality(f)
        assert f.page_quality_class == "digital_clean"
        assert f.page_quality_score > 0.6

    def test_noisy_page_classified_as_digital_noisy(self):
        f = analyze_page_text(NOISY_GARBLED_TEXT)
        classify_page_quality(f)
        assert f.page_quality_class == "digital_noisy"
        assert f.page_quality_score < 0.7

    def test_empty_page_classified_as_likely_scanned(self):
        f = analyze_page_text(EMPTY_PAGE)
        classify_page_quality(f)
        assert f.page_quality_class == "likely_scanned"
        assert f.page_quality_score == 0.0

    def test_low_text_page_classified(self):
        f = analyze_page_text(LOW_TEXT_PAGE)
        classify_page_quality(f)
        # "Page 42\n\n\n" has < 30 chars so near_empty triggers -> likely_scanned
        assert f.page_quality_class in ("low_text", "likely_scanned")

    def test_table_page_gets_reasonable_score(self):
        f = analyze_page_text(TABLE_HEAVY_TEXT)
        classify_page_quality(f)
        # Tables should not be penalized severely - may be mixed due to digit content
        assert f.page_quality_score > 0.3
        assert f.page_quality_class in ("digital_clean", "mixed_or_uncertain", "digital_noisy")

    def test_score_is_bounded_0_1(self):
        for text in [CLEAN_DIGITAL_TEXT, NOISY_GARBLED_TEXT, LOW_TEXT_PAGE, EMPTY_PAGE]:
            f = analyze_page_text(text)
            classify_page_quality(f)
            assert 0.0 <= f.page_quality_score <= 1.0


# ---------------------------------------------------------------------------
# Document-level aggregation tests
# ---------------------------------------------------------------------------

class TestSummarizeDocumentQuality:
    """Tests for summarize_document_quality."""

    def _make_pages(self, texts):
        pages = []
        for i, t in enumerate(texts, 1):
            f = analyze_page_text(t, page_number=i, source_pdf="test.pdf")
            classify_page_quality(f)
            pages.append(f)
        return pages

    def _make_synthetic_pages(self, class_spec):
        """Create synthetic page features with exact class/score values.

        class_spec: list of (class_name, quality_score) tuples
        """
        pages = []
        for i, (cls, score) in enumerate(class_spec, 1):
            f = PageQualityFeatures(
                page_number=i,
                source_pdf="synth.pdf",
                extracted_char_count=500 if cls != "likely_scanned" else 0,
                page_quality_class=cls,
                page_quality_score=score,
            )
            pages.append(f)
        return pages

    def test_all_clean_pages(self):
        pages = self._make_pages([CLEAN_DIGITAL_TEXT] * 5)
        s = summarize_document_quality(pages, "test_doc", "test.pdf")
        assert s.digital_clean_pages == 5
        assert s.dominant_document_quality_class == "digital_clean"
        assert s.mean_page_quality_score > 0.6

    def test_all_empty_pages(self):
        pages = self._make_pages([EMPTY_PAGE] * 3)
        s = summarize_document_quality(pages, "empty_doc", "empty.pdf")
        assert s.likely_scanned_pages == 3
        assert s.dominant_document_quality_class == "mostly_scanned"

    def test_mixed_pages(self):
        texts = [CLEAN_DIGITAL_TEXT, NOISY_GARBLED_TEXT, EMPTY_PAGE, LOW_TEXT_PAGE, TABLE_HEAVY_TEXT]
        pages = self._make_pages(texts)
        s = summarize_document_quality(pages, "mixed_doc", "mixed.pdf")
        assert s.pages_analyzed == 5
        # With heterogeneous pages, classification depends on exact class distribution
        assert s.dominant_document_quality_class in (
            "mixed_quality", "digital_noisy", "mostly_scanned"
        )

    def test_empty_feature_list(self):
        s = summarize_document_quality([], "empty", "none.pdf")
        assert s.dominant_document_quality_class == "poor_extractability"

    def test_total_pages_preserved(self):
        pages = self._make_pages([CLEAN_DIGITAL_TEXT] * 3)
        s = summarize_document_quality(pages, "doc", "doc.pdf", total_pages=100)
        assert s.total_pages == 100
        assert s.pages_analyzed == 3

    def test_fractions_sum_correctly(self):
        texts = [CLEAN_DIGITAL_TEXT, NOISY_GARBLED_TEXT, EMPTY_PAGE]
        pages = self._make_pages(texts)
        s = summarize_document_quality(pages, "doc", "doc.pdf")
        total = (
            s.clean_fraction
            + s.noisy_fraction
            + s.low_text_fraction
            + s.likely_scanned_fraction
            + s.mixed_or_uncertain_pages / s.pages_analyzed
        )
        assert abs(total - 1.0) < 0.01


# ---------------------------------------------------------------------------
# Document-level aggregation calibration tests
# ---------------------------------------------------------------------------

class TestDocumentLevelCalibration:
    """Tests for calibrated document-level aggregation rules.

    The aggregation was calibrated against a 4-document human-labeled pilot.
    digital_clean now requires ALL of:
        - clean_fraction >= 0.85
        - mean_page_quality_score >= 0.78
        - degraded_fraction (scanned+noisy+mixed) <= 0.10
    """

    def _make_synthetic_pages(self, class_spec):
        """class_spec: list of (class_name, quality_score) tuples"""
        pages = []
        for i, (cls, score) in enumerate(class_spec, 1):
            f = PageQualityFeatures(
                page_number=i,
                source_pdf="synth.pdf",
                extracted_char_count=500 if cls != "likely_scanned" else 0,
                page_quality_class=cls,
                page_quality_score=score,
            )
            pages.append(f)
        return pages

    def test_clean_born_digital_doc_is_digital_clean(self):
        """A truly born-digital doc with 95%+ clean pages and high scores."""
        spec = [("digital_clean", 0.82)] * 19 + [("low_text", 0.73)]
        pages = self._make_synthetic_pages(spec)
        s = summarize_document_quality(pages, "clean_doc", "clean.pdf")
        # clean_fraction=0.95, mean~0.815, degraded=0.0 (low_text excluded)
        assert s.dominant_document_quality_class == "digital_clean"

    def test_scan_derived_doc_with_good_ocr_is_mixed(self):
        """A scan-origin doc where OCR is readable but mean score is below 0.78."""
        # 88% clean at 0.77 avg, 9% mixed at 0.68, 3% scanned
        spec = (
            [("digital_clean", 0.77)] * 44
            + [("mixed_or_uncertain", 0.68)] * 4
            + [("likely_scanned", 0.0)] * 2
        )
        pages = self._make_synthetic_pages(spec)
        s = summarize_document_quality(pages, "scan_doc", "scan.pdf")
        # clean_frac=0.88, mean~0.745, degraded_frac=0.12 -> fails all 3 guards
        assert s.dominant_document_quality_class == "mixed_quality"

    def test_heavily_scanned_doc_is_mostly_scanned(self):
        """A doc where 50%+ pages appear scanned."""
        spec = (
            [("likely_scanned", 0.0)] * 6
            + [("digital_clean", 0.80)] * 4
        )
        pages = self._make_synthetic_pages(spec)
        s = summarize_document_quality(pages, "scan_heavy", "scan.pdf")
        assert s.dominant_document_quality_class == "mostly_scanned"

    def test_table_heavy_clean_doc_is_digital_clean(self):
        """A born-digital table-heavy doc with some low-text section-divider pages.

        Low-text pages (section dividers, blank pages) should not prevent
        digital_clean classification since they don't indicate scan origin.
        """
        # 87% clean at 0.80, 10% low_text (section dividers), 3% mixed at 0.78
        spec = (
            [("digital_clean", 0.80)] * 87
            + [("low_text", 0.72)] * 10
            + [("mixed_or_uncertain", 0.78)] * 3
        )
        pages = self._make_synthetic_pages(spec)
        s = summarize_document_quality(pages, "table_doc", "table.pdf")
        # clean_frac=0.87, degraded(mixed only, excl low_text)=0.03
        # mean = (87*0.80 + 10*0.72 + 3*0.78)/100 = 0.7914
        assert s.dominant_document_quality_class == "digital_clean"

    def test_borderline_clean_fraction_below_threshold_is_mixed(self):
        """A doc with 84% clean pages just below the 0.85 threshold."""
        spec = (
            [("digital_clean", 0.82)] * 84
            + [("mixed_or_uncertain", 0.70)] * 16
        )
        pages = self._make_synthetic_pages(spec)
        s = summarize_document_quality(pages, "borderline", "borderline.pdf")
        # clean_frac=0.84 < 0.85 -> fails first guard
        assert s.dominant_document_quality_class == "mixed_quality"

    def test_high_clean_fraction_but_low_mean_score_is_mixed(self):
        """A doc with 96% clean pages but low mean quality scores.

        This pattern occurs in scan-derived docs where OCR text passes
        page-level digital_clean thresholds but at lower quality.
        """
        spec = [("digital_clean", 0.76)] * 96 + [("mixed_or_uncertain", 0.72)] * 4
        pages = self._make_synthetic_pages(spec)
        s = summarize_document_quality(pages, "low_mean", "low_mean.pdf")
        # clean_frac=0.96, mean=0.7584 < 0.78 -> fails mean guard
        assert s.dominant_document_quality_class == "mixed_quality"

    def test_degraded_fraction_excludes_low_text(self):
        """Low-text pages should not count toward degraded fraction.

        A born-digital doc with section divider pages (low_text) should
        still be digital_clean if other guards pass.
        """
        spec = (
            [("digital_clean", 0.83)] * 85
            + [("low_text", 0.70)] * 15
        )
        pages = self._make_synthetic_pages(spec)
        s = summarize_document_quality(pages, "dividers", "dividers.pdf")
        # clean_frac=0.85, degraded(excl low_text)=0.0, mean=0.8105
        assert s.dominant_document_quality_class == "digital_clean"


# ---------------------------------------------------------------------------
# Output persistence tests
# ---------------------------------------------------------------------------

class TestWriteQualityOutputs:
    """Tests for write_quality_outputs."""

    def test_writes_all_files(self, tmp_path):
        pages = []
        for i, text in enumerate([CLEAN_DIGITAL_TEXT, NOISY_GARBLED_TEXT], 1):
            f = analyze_page_text(text, page_number=i, source_pdf="test.pdf")
            classify_page_quality(f)
            pages.append(f)

        doc = summarize_document_quality(pages, "test_doc", "test.pdf")

        paths = write_quality_outputs(pages, [doc], tmp_path)

        assert paths["page_quality_jsonl"].exists()
        assert paths["document_quality_json"].exists()
        assert paths["document_quality_csv"].exists()

        # Verify JSONL has correct number of lines
        with open(paths["page_quality_jsonl"]) as fh:
            lines = fh.readlines()
        assert len(lines) == 2

        # Verify JSON is valid
        with open(paths["document_quality_json"]) as fh:
            data = json.load(fh)
        assert len(data) == 1
        assert data[0]["document_id"] == "test_doc"

        # Verify CSV has header + 1 data row
        with open(paths["document_quality_csv"]) as fh:
            reader = list(csv.reader(fh))
        assert len(reader) == 2  # header + 1 row

    def test_empty_outputs(self, tmp_path):
        paths = write_quality_outputs([], [], tmp_path)
        assert paths["page_quality_jsonl"].exists()


# ---------------------------------------------------------------------------
# Failure taxonomy helper tests
# ---------------------------------------------------------------------------

class TestFailureTaxonomyHelpers:
    """Tests for failure taxonomy extension points."""

    def test_is_ingestion_related_failure_for_poor_doc(self):
        s = DocumentQualitySummary(
            document_id="bad_doc",
            source_path="bad_doc.pdf",
            mean_page_quality_score=0.2,
            dominant_document_quality_class="poor_extractability",
        )
        assert is_ingestion_related_failure("bad_doc.pdf", [s]) is True

    def test_is_ingestion_related_failure_for_good_doc(self):
        s = DocumentQualitySummary(
            document_id="good_doc",
            source_path="good_doc.pdf",
            mean_page_quality_score=0.85,
            dominant_document_quality_class="digital_clean",
        )
        assert is_ingestion_related_failure("good_doc.pdf", [s]) is False

    def test_get_chunk_page_quality_found(self):
        f = PageQualityFeatures(page_number=3, source_pdf="test.pdf")
        result = get_chunk_page_quality("test.pdf", 3, [f])
        assert result is f

    def test_get_chunk_page_quality_not_found(self):
        f = PageQualityFeatures(page_number=3, source_pdf="test.pdf")
        result = get_chunk_page_quality("other.pdf", 3, [f])
        assert result is None


# Need csv import for test
import csv
