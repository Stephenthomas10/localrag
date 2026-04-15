"""Tests for the structure-aware chunker."""

import pytest
from src.ingestion.structure_chunker import (
    chunk_document,
    ChunkingConfig,
    ChunkType,
    _parse_blocks,
    _split_table,
)


class TestParseBlocks:
    """Tests for block parsing."""

    def test_parse_heading(self):
        text = "# Main Heading\n\nSome paragraph text."
        blocks = _parse_blocks(text)

        assert len(blocks) == 2
        assert blocks[0]['type'] == 'heading'
        assert blocks[0]['level'] == 1
        assert blocks[0]['text'] == '# Main Heading'

    def test_parse_multiple_heading_levels(self):
        text = "# H1\n## H2\n### H3"
        blocks = _parse_blocks(text)

        assert len(blocks) == 3
        assert blocks[0]['level'] == 1
        assert blocks[1]['level'] == 2
        assert blocks[2]['level'] == 3

    def test_parse_table(self):
        text = """| Col1 | Col2 |
|------|------|
| A    | B    |
| C    | D    |"""
        blocks = _parse_blocks(text)

        assert len(blocks) == 1
        assert blocks[0]['type'] == 'table'
        assert '| Col1 | Col2 |' in blocks[0]['text']

    def test_parse_list(self):
        text = """- Item 1
- Item 2
- Item 3"""
        blocks = _parse_blocks(text)

        assert len(blocks) == 1
        assert blocks[0]['type'] == 'list'

    def test_parse_paragraph(self):
        text = "This is a simple paragraph of text."
        blocks = _parse_blocks(text)

        assert len(blocks) == 1
        assert blocks[0]['type'] == 'paragraph'


class TestChunkDocument:
    """Tests for document chunking."""

    def test_basic_chunking(self):
        text = """# Introduction

This is the introduction paragraph with some content.

# Methods

This is the methods section with details."""

        chunks, stats = chunk_document(text, "test.pdf")

        assert len(chunks) > 0
        assert stats.total_chunks == len(chunks)

    def test_heading_preserved_in_section_path(self):
        text = """# Main Section

Some content here.

## Subsection

More content."""

        config = ChunkingConfig(preserve_headings=True)
        chunks, stats = chunk_document(text, "test.pdf", config)

        # Find chunk with subsection
        subsection_chunks = [c for c in chunks if 'Subsection' in ' '.join(c.section_path)]
        assert len(subsection_chunks) > 0

    def test_table_preserved_as_single_chunk(self):
        text = """# Data

| Name | Value |
|------|-------|
| A    | 1     |
| B    | 2     |

Some text after."""

        config = ChunkingConfig(preserve_tables=True, max_chunk_chars=2000)
        chunks, stats = chunk_document(text, "test.pdf", config)

        table_chunks = [c for c in chunks if c.chunk_type == ChunkType.TABLE]
        assert len(table_chunks) >= 1

    def test_chunk_size_limits(self):
        # Create a long paragraph
        long_para = "This is a sentence. " * 100

        text = f"""# Section

{long_para}"""

        config = ChunkingConfig(max_chunk_chars=500, min_chunk_chars=50)
        chunks, stats = chunk_document(text, "test.pdf", config)

        # All chunks should respect size limits (with some tolerance)
        for chunk in chunks:
            assert chunk.char_len <= config.max_chunk_chars * 1.5  # Allow some overflow

    def test_fixed_size_chunking(self):
        text = "Sentence one. " * 50

        config = ChunkingConfig(
            strategy="fixed_size",
            max_chunk_chars=200,
            overlap_chars=50,
        )
        chunks, stats = chunk_document(text, "test.pdf", config)

        assert len(chunks) > 1
        assert all(c.chunk_type == ChunkType.PARAGRAPH for c in chunks)

    def test_empty_text(self):
        chunks, stats = chunk_document("", "test.pdf")

        assert len(chunks) == 0
        assert stats.total_chunks == 0

    def test_chunk_metadata(self):
        import re
        text = "# Heading\n\nSome content."
        chunks, stats = chunk_document(text, "test.pdf")

        for chunk in chunks:
            # Chunk ID format: {pdf_stem}_{12-char-hex-hash}
            assert chunk.chunk_id.startswith("test_")
            assert re.match(r"^test_[0-9a-f]{12}$", chunk.chunk_id), f"Invalid chunk_id format: {chunk.chunk_id}"
            assert chunk.source_pdf == "test.pdf"
            assert chunk.char_len == len(chunk.text)


class TestSplitTable:
    """Tests for table splitting."""

    def test_small_table_not_split(self):
        table = """| A | B |
|---|---|
| 1 | 2 |"""

        chunks = _split_table(table, max_chars=1000, max_rows=20)
        assert len(chunks) == 1

    def test_large_table_split_by_rows(self):
        rows = ["| A | B |", "|---|---|"]
        for i in range(30):
            rows.append(f"| {i} | {i*2} |")
        table = "\n".join(rows)

        chunks = _split_table(table, max_chars=10000, max_rows=10)

        # Should be split into multiple chunks
        assert len(chunks) >= 3

        # Each chunk should have the header
        for chunk in chunks:
            assert "| A | B |" in chunk

    def test_header_preserved_in_splits(self):
        table = """| Header1 | Header2 |
|---------|---------|
| Row1A   | Row1B   |
| Row2A   | Row2B   |
| Row3A   | Row3B   |"""

        chunks = _split_table(table, max_chars=100, max_rows=2)

        for chunk in chunks:
            assert "| Header1 | Header2 |" in chunk


class TestChunkingStats:
    """Tests for chunking statistics."""

    def test_stats_accuracy(self):
        text = """# Heading 1

Paragraph content.

| Table |
|-------|
| Data  |

- List item 1
- List item 2"""

        chunks, stats = chunk_document(text, "test.pdf")

        assert stats.total_chunks == len(chunks)
        if chunks:
            sizes = [c.char_len for c in chunks]
            assert stats.max_chunk_size == max(sizes)
            assert stats.min_chunk_size == min(sizes)
