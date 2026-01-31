"""Tests for the text cleanup module."""

import pytest
from src.ingestion.cleanup import (
    cleanup_text,
    _remove_headers_footers,
    _remove_page_numbers,
    _dehyphenate,
    _normalize_whitespace,
    _find_table_ranges,
    cleanup_for_chunking,
)


class TestHeaderFooterRemoval:
    """Tests for header/footer detection and removal."""

    def test_remove_repeated_header(self):
        # Simulate a document with repeated header
        lines = [
            "Company Name - Confidential",
            "",
            "Page content line 1",
            "Page content line 2",
            "",
            "Company Name - Confidential",
            "",
            "Page content line 3",
            "Page content line 4",
            "",
            "Company Name - Confidential",
            "",
            "Page content line 5",
        ]
        text = "\n".join(lines)

        cleaned, stats = cleanup_text(
            text,
            remove_headers_footers=True,
            min_header_frequency=0.3,  # Lower threshold for test
        )

        # The repeated header should be removed
        assert "Company Name - Confidential" not in cleaned
        assert "Page content line 1" in cleaned
        assert stats.headers_removed > 0

    def test_preserve_unique_lines(self):
        text = """Unique line 1
Unique line 2
Unique line 3"""

        cleaned, stats = cleanup_text(text, remove_headers_footers=True)

        assert "Unique line 1" in cleaned
        assert "Unique line 2" in cleaned
        assert "Unique line 3" in cleaned


class TestPageNumberRemoval:
    """Tests for page number pattern removal."""

    def test_remove_simple_page_numbers(self):
        text = """Content on page one.

1

Content on page two.

2

Content on page three.

3"""

        cleaned, stats = cleanup_text(text, remove_page_numbers=True)

        # Page numbers should be removed
        lines = [l.strip() for l in cleaned.split('\n') if l.strip()]
        for line in lines:
            assert line not in ['1', '2', '3']

    def test_remove_page_x_format(self):
        text = """Content here.

Page 1

More content.

Page 2"""

        cleaned, stats = cleanup_text(
            text,
            remove_page_numbers=True,
            remove_headers_footers=False,
        )

        assert "Page 1" not in cleaned
        assert "Page 2" not in cleaned

    def test_remove_page_x_of_y(self):
        text = """Content.

1 of 10

More content.

2 of 10"""

        cleaned, stats = cleanup_text(text, remove_page_numbers=True)

        assert "1 of 10" not in cleaned
        assert "2 of 10" not in cleaned

    def test_preserve_numbers_in_text(self):
        text = "There are 42 items in the list."

        cleaned, stats = cleanup_text(text, remove_page_numbers=True)

        assert "42" in cleaned


class TestDehyphenation:
    """Tests for dehyphenation of line-broken words."""

    def test_basic_dehyphenation(self):
        text = "This is an exam-\nple of hyphenation."

        cleaned, stats = cleanup_text(text, dehyphenate=True)

        assert "example" in cleaned
        assert "exam-\n" not in cleaned
        assert stats.dehyphenations >= 1

    def test_multiple_dehyphenations(self):
        text = """The docu-
ment contains multi-
ple hyphenated words."""

        cleaned, stats = cleanup_text(text, dehyphenate=True)

        assert "document" in cleaned
        assert "multiple" in cleaned

    def test_preserve_real_hyphens(self):
        text = "This is a well-known fact."

        cleaned, stats = cleanup_text(text, dehyphenate=True)

        assert "well-known" in cleaned


class TestWhitespaceNormalization:
    """Tests for whitespace normalization."""

    def test_collapse_multiple_spaces(self):
        text = "Too    many    spaces."

        cleaned, stats = cleanup_text(text, normalize_whitespace=True)

        assert "Too many spaces." in cleaned
        assert "    " not in cleaned

    def test_collapse_multiple_blank_lines(self):
        text = "Line 1\n\n\n\n\n\nLine 2"

        cleaned, stats = cleanup_text(text, normalize_whitespace=True)

        # Should have at most 3 consecutive newlines
        assert "\n\n\n\n" not in cleaned

    def test_strip_trailing_whitespace(self):
        text = "Line with trailing spaces   \nAnother line   "

        cleaned, stats = cleanup_text(text, normalize_whitespace=True)

        lines = cleaned.split('\n')
        for line in lines:
            assert line == line.rstrip()


class TestTablePreservation:
    """Tests for preserving table formatting during cleanup."""

    def test_preserve_table_structure(self):
        text = """| Header 1 | Header 2 |
|----------|----------|
| Cell 1   | Cell 2   |
| Cell 3   | Cell 4   |

Some text after the table."""

        cleaned, stats = cleanup_text(text, preserve_tables=True)

        # Table structure should be intact
        assert "| Header 1 | Header 2 |" in cleaned
        assert "| Cell 1   | Cell 2   |" in cleaned

    def test_find_table_ranges(self):
        lines = [
            "Before table",
            "| A | B |",
            "|---|---|",
            "| 1 | 2 |",
            "After table",
        ]

        ranges = _find_table_ranges(lines)

        assert len(ranges) == 1
        assert ranges[0][0] == 1  # Start at line 1
        assert ranges[0][1] == 4  # End at line 4


class TestCleanupStats:
    """Tests for cleanup statistics tracking."""

    def test_stats_tracking(self):
        text = """Header Line
Content here.
1
More content.
Header Line
Even more.
2"""

        cleaned, stats = cleanup_text(
            text,
            remove_headers_footers=True,
            remove_page_numbers=True,
            normalize_whitespace=True,
            min_header_frequency=0.3,
        )

        assert stats.original_chars > 0
        assert stats.cleaned_chars <= stats.original_chars
        assert stats.whitespace_normalized is True


class TestCleanupForChunking:
    """Tests for the lighter chunking-specific cleanup."""

    def test_removes_short_lines(self):
        text = "Good content.\n.\nMore good content."

        cleaned = cleanup_for_chunking(text)

        # The single period line should be removed
        lines = [l for l in cleaned.split('\n') if l.strip()]
        assert all(len(l.strip()) > 2 for l in lines)

    def test_normalizes_whitespace(self):
        text = "Multiple   spaces   here."

        cleaned = cleanup_for_chunking(text)

        assert "   " not in cleaned
