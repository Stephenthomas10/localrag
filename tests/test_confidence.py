"""Tests for the confidence scoring module."""

import pytest
from src.ingestion.confidence import (
    compute_confidence,
    quick_confidence_check,
    is_scanned_pdf,
    ConfidenceThresholds,
    ConfidenceReport,
)


class TestConfidenceScoring:
    """Tests for confidence score computation."""

    def test_high_confidence_clean_text(self):
        """Clean, well-formatted text should have high confidence."""
        text = """
        This is a well-formatted document with proper sentences.
        It contains multiple paragraphs of readable content.
        The text is coherent and follows proper formatting conventions.
        Each line has a reasonable length and contains mostly alphabetic characters.
        """

        report = compute_confidence(text)

        assert report.confidence > 0.7
        assert not report.needs_ocr
        assert report.alpha_ratio > 0.7

    def test_low_confidence_garbage_text(self):
        """Garbage/corrupted text should have low confidence."""
        # Simulate OCR garbage
        text = "x$#@ 8*&^ !!!! ???? .... ,,,, ;;;; :::: " * 50

        report = compute_confidence(text)

        assert report.confidence < 0.5
        assert report.needs_ocr
        assert len(report.reasons) > 0

    def test_low_confidence_empty_text(self):
        """Empty text should have zero confidence."""
        report = compute_confidence("")

        assert report.confidence == 0.0
        assert report.needs_ocr
        assert "Empty text content" in report.reasons

    def test_low_confidence_short_text(self):
        """Very short text should have low confidence."""
        text = "abc"

        report = compute_confidence(text)

        assert report.confidence < 0.5
        assert report.extracted_char_count == 3

    def test_alpha_ratio_calculation(self):
        """Alpha ratio should reflect letter proportion."""
        # Mostly letters
        text_alpha = "This is all alphabetic text with no numbers"
        report_alpha = compute_confidence(text_alpha)

        # Mostly numbers
        text_numeric = "123 456 789 012 345 678 901 234"
        report_numeric = compute_confidence(text_numeric)

        assert report_alpha.alpha_ratio > report_numeric.alpha_ratio

    def test_garbage_rate_detection(self):
        """Should detect non-printable characters."""
        # Text with control characters
        text_clean = "Clean text here"
        text_garbage = "Clean text\x00\x01\x02\x03 with garbage"

        report_clean = compute_confidence(text_clean)
        report_garbage = compute_confidence(text_garbage)

        assert report_garbage.garbage_rate > report_clean.garbage_rate

    def test_repeated_line_detection(self):
        """Should detect repeated lines (headers/footers)."""
        text_normal = """Line 1
Line 2
Line 3
Line 4
Line 5"""

        text_repeated = """Header Line
Content 1
Header Line
Content 2
Header Line
Content 3
Header Line"""

        report_normal = compute_confidence(text_normal)
        report_repeated = compute_confidence(text_repeated)

        assert report_repeated.repeated_line_rate > report_normal.repeated_line_rate

    def test_custom_thresholds(self):
        """Custom thresholds should affect needs_ocr decision."""
        text = "Some moderately okay text with reasonable content here."

        # Default thresholds
        report_default = compute_confidence(text)

        # Very strict thresholds
        strict = ConfidenceThresholds(min_confidence=0.99)
        report_strict = compute_confidence(text, thresholds=strict)

        # Very lenient thresholds
        lenient = ConfidenceThresholds(min_confidence=0.1)
        report_lenient = compute_confidence(text, thresholds=lenient)

        # Same confidence, different needs_ocr
        assert report_strict.needs_ocr  # Strict = more likely to need OCR
        assert not report_lenient.needs_ocr  # Lenient = less likely

    def test_table_presence_detection(self):
        """Should detect table presence in text."""
        text_with_table = """
Some text.

| Column 1 | Column 2 |
|----------|----------|
| Value 1  | Value 2  |

More text.
"""
        text_without_table = "Just regular text without any tables."

        report_table = compute_confidence(text_with_table)
        report_no_table = compute_confidence(text_without_table)

        assert report_table.table_presence is True
        assert report_no_table.table_presence is False


class TestQuickConfidenceCheck:
    """Tests for the quick confidence check."""

    def test_quick_empty_text(self):
        assert quick_confidence_check("") == 0.0

    def test_quick_very_short(self):
        assert quick_confidence_check("ab") < 0.2

    def test_quick_good_text(self):
        text = "This is a reasonable piece of text with proper content."
        assert quick_confidence_check(text) > 0.5

    def test_quick_low_alpha_ratio(self):
        text = "12345 67890 !@#$% ^&*()"
        assert quick_confidence_check(text) < 0.6


class TestScannedPdfDetection:
    """Tests for scanned PDF detection heuristic."""

    def test_detects_empty_as_scanned(self):
        assert is_scanned_pdf("") is True
        assert is_scanned_pdf("  ") is True

    def test_detects_short_text_as_scanned(self):
        assert is_scanned_pdf("abc") is True

    def test_detects_fragmented_text_as_scanned(self):
        # Simulate OCR on image: very short lines
        text = "\n".join(["ab", "cd", "ef", "gh", "ij"] * 20)
        assert is_scanned_pdf(text) is True

    def test_good_text_not_scanned(self):
        text = """
        This is a proper document with full sentences.
        Each line contains a reasonable amount of text.
        The formatting suggests born-digital content.
        """
        assert is_scanned_pdf(text) is False


class TestConfidenceReport:
    """Tests for the ConfidenceReport dataclass."""

    def test_report_fields(self):
        report = ConfidenceReport()

        assert report.confidence == 0.0
        assert report.needs_ocr is False
        assert report.reasons == []
        assert report.warnings == []

    def test_report_reasons_populated(self):
        text = "x" * 10  # Very short

        report = compute_confidence(text)

        # Should have reasons for low confidence
        assert len(report.reasons) > 0

    def test_scores_bounded(self):
        """All scores should be between 0 and 1."""
        text = "Normal text content for testing."

        report = compute_confidence(text)

        assert 0 <= report.confidence <= 1
        assert 0 <= report.alpha_score <= 1
        assert 0 <= report.garbage_score <= 1
        assert 0 <= report.char_count_score <= 1
