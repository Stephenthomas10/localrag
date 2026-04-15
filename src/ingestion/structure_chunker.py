"""Structure-aware document chunking for RAG."""

import re
import hashlib
from typing import Optional
from dataclasses import dataclass, field
from enum import Enum
from pydantic import BaseModel
from loguru import logger


class ChunkType(str, Enum):
    """Type of content chunk."""
    PARAGRAPH = "paragraph"
    HEADING = "heading"
    TABLE = "table"
    LIST = "list"
    CAPTION = "caption"
    CODE = "code"
    MIXED = "mixed"


def _normalize_text_for_hash(text: str) -> str:
    """Normalize text for deterministic hashing.

    - Lowercase
    - Collapse whitespace
    - Strip leading/trailing whitespace
    """
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def generate_chunk_id(
    pdf_stem: str,
    pdf_sha256: Optional[str],
    page_span: list[int],
    section_path: list[str],
    text: str,
) -> str:
    """Generate a deterministic chunk ID from stable fields.

    ID format: {pdf_stem}_{sha1_hash[:12]}

    The hash is computed from:
    - pdf_sha256 (if available, ensures cross-machine stability)
    - page_span (sorted list of page numbers)
    - section_path (list of section headings)
    - normalized text (lowercase, whitespace-collapsed)

    This ensures:
    - Same PDF content + same chunking = same chunk IDs
    - IDs are stable across runs and machines
    - Different text content = different IDs
    """
    # Build hash input string
    parts = []

    # Include PDF hash for cross-machine stability
    if pdf_sha256:
        parts.append(f"pdf:{pdf_sha256}")
    else:
        # Fallback: use PDF stem (less stable across machines)
        parts.append(f"stem:{pdf_stem}")

    # Include page span (sorted for stability)
    sorted_pages = sorted(page_span) if page_span else []
    parts.append(f"pages:{','.join(map(str, sorted_pages))}")

    # Include section path
    parts.append(f"section:{'/'.join(section_path)}")

    # Include normalized text
    text_norm = _normalize_text_for_hash(text)
    parts.append(f"text:{text_norm}")

    # Compute SHA1 hash
    hash_input = '\n'.join(parts).encode('utf-8')
    hash_digest = hashlib.sha1(hash_input).hexdigest()[:12]

    return f"{pdf_stem}_{hash_digest}"


class Chunk(BaseModel):
    """A document chunk with metadata."""
    chunk_id: str
    source_pdf: str
    page_span: list[int] = []
    section_path: list[str] = []
    chunk_type: ChunkType = ChunkType.PARAGRAPH
    text: str
    char_len: int = 0
    # New fields for Phase 1
    pdf_sha256: Optional[str] = None  # PDF content hash for reproducibility
    text_rerank: Optional[str] = None  # Enhanced text for reranking (section context + text)

    def model_post_init(self, __context):
        if self.char_len == 0:
            self.char_len = len(self.text)


@dataclass
class ChunkingConfig:
    """Configuration for chunking behavior."""
    max_chunk_chars: int = 1500
    min_chunk_chars: int = 100
    overlap_chars: int = 150
    preserve_tables: bool = True
    preserve_headings: bool = True
    table_max_rows_per_chunk: int = 20
    strategy: str = "structure_aware"  # or "fixed_size"
    # Phase 1: PDF hash for deterministic chunk IDs
    pdf_sha256: Optional[str] = None
    # Phase 1: Generate text_rerank field for better reranking signal
    generate_rerank_text: bool = True


@dataclass
class ChunkingStats:
    """Statistics from chunking process."""
    total_chunks: int = 0
    paragraphs: int = 0
    headings: int = 0
    tables: int = 0
    lists: int = 0
    avg_chunk_size: float = 0.0
    max_chunk_size: int = 0
    min_chunk_size: int = 0


def _generate_rerank_text(
    text: str,
    section_path: list[str],
    chunk_type: ChunkType,
) -> str:
    """Generate enhanced text for reranking.

    For paragraphs/headings/lists:
        - Prepend section context: "Section > Subsection > text"
    For tables:
        - Convert to dense sentence format for better cross-encoder matching
    """
    if chunk_type == ChunkType.TABLE:
        return _table_to_sentences(text)
    else:
        # Prepend section path for context
        if section_path:
            prefix = " > ".join(section_path) + "\n"
            return prefix + text
        return text


def _table_to_sentences(table_text: str) -> str:
    """Convert markdown table to dense sentence representation.

    Example input:
        | Name | Value |
        |------|-------|
        | Alpha | 100 |
        | Beta | 200 |

    Example output:
        "Name: Alpha, Value: 100. Name: Beta, Value: 200."

    This provides a more natural language representation for cross-encoders.
    """
    lines = table_text.strip().split('\n')
    if len(lines) < 2:
        return table_text

    # Parse header row
    header_line = lines[0]
    headers = [h.strip() for h in header_line.split('|') if h.strip()]

    if not headers:
        return table_text

    # Find data rows (skip separator line with dashes)
    data_rows = []
    for line in lines[1:]:
        # Skip separator lines
        if re.match(r'^[\|\s\-:]+$', line.strip()):
            continue
        cells = [c.strip() for c in line.split('|') if c.strip()]
        if cells:
            data_rows.append(cells)

    if not data_rows:
        return table_text

    # Convert to sentences
    sentences = []
    for row in data_rows[:10]:  # Limit to first 10 rows for brevity
        parts = []
        for i, cell in enumerate(row):
            if i < len(headers) and cell:
                parts.append(f"{headers[i]}: {cell}")
        if parts:
            sentences.append(", ".join(parts))

    if not sentences:
        return table_text

    result = ". ".join(sentences) + "."

    # Add table indicator for context
    return f"[TABLE] {result}"


def chunk_document(
    text: str,
    source_pdf: str,
    config: Optional[ChunkingConfig] = None,
    page_boundaries: Optional[list[int]] = None,
) -> tuple[list[Chunk], ChunkingStats]:
    """
    Chunk a document using structure-aware or fixed-size strategy.

    Structure-aware chunking:
    - Respects heading boundaries
    - Keeps paragraphs together when possible
    - Preserves tables as single chunks
    - Maintains section context

    Args:
        text: Markdown text to chunk
        source_pdf: Source PDF filename
        config: Chunking configuration
        page_boundaries: Optional line numbers where pages start

    Returns:
        Tuple of (list of chunks, chunking stats)
    """
    if config is None:
        config = ChunkingConfig()

    stats = ChunkingStats()

    if not text.strip():
        return [], stats

    if config.strategy == "fixed_size":
        chunks = _fixed_size_chunk(text, source_pdf, config)
    else:
        chunks = _structure_aware_chunk(text, source_pdf, config, page_boundaries)

    # FALLBACK: If no chunks but input has content, create a single fallback chunk
    if not chunks and text.strip():
        logger.warning("Structure-aware chunking produced 0 chunks; creating fallback chunk")
        chunks = _fallback_chunk(text, source_pdf, config)

    # Compute stats
    stats.total_chunks = len(chunks)
    if chunks:
        sizes = [c.char_len for c in chunks]
        stats.avg_chunk_size = sum(sizes) / len(sizes)
        stats.max_chunk_size = max(sizes)
        stats.min_chunk_size = min(sizes)

        for chunk in chunks:
            if chunk.chunk_type == ChunkType.PARAGRAPH:
                stats.paragraphs += 1
            elif chunk.chunk_type == ChunkType.HEADING:
                stats.headings += 1
            elif chunk.chunk_type == ChunkType.TABLE:
                stats.tables += 1
            elif chunk.chunk_type == ChunkType.LIST:
                stats.lists += 1

    logger.info(
        f"Chunked document into {stats.total_chunks} chunks "
        f"(avg {stats.avg_chunk_size:.0f} chars)"
    )

    return chunks, stats


def _structure_aware_chunk(
    text: str,
    source_pdf: str,
    config: ChunkingConfig,
    page_boundaries: Optional[list[int]] = None,
) -> list[Chunk]:
    """
    Structure-aware chunking that respects document structure.
    """
    chunks = []
    # Extract PDF stem for chunk ID generation
    pdf_stem = source_pdf.replace('.pdf', '').replace('.PDF', '')

    # Parse into blocks
    blocks = _parse_blocks(text)

    # Track current section path
    section_path: list[str] = []
    current_content: list[str] = []
    current_type = ChunkType.PARAGRAPH
    current_chars = 0

    def flush_chunk():
        nonlocal current_content, current_chars, current_type
        if current_content:
            chunk_text = '\n'.join(current_content).strip()
            # Allow smaller chunks if they have structure (headings, tables)
            # or if we have section context
            has_structure = (
                current_type in (ChunkType.TABLE, ChunkType.HEADING, ChunkType.LIST) or
                len(section_path) > 0
            )
            # For structured content, use much lower minimum (20 chars)
            # This ensures we don't discard valuable semantic chunks
            min_size = 20 if has_structure else config.min_chunk_chars

            if len(chunk_text) >= min_size or current_type == ChunkType.TABLE:
                # Generate deterministic chunk ID
                chunk_id = generate_chunk_id(
                    pdf_stem=pdf_stem,
                    pdf_sha256=config.pdf_sha256,
                    page_span=[],  # Page tracking would require more work
                    section_path=section_path.copy(),
                    text=chunk_text,
                )
                # Generate rerank text if enabled
                text_rerank = None
                if config.generate_rerank_text:
                    text_rerank = _generate_rerank_text(
                        chunk_text, section_path.copy(), current_type
                    )
                chunks.append(Chunk(
                    chunk_id=chunk_id,
                    source_pdf=source_pdf,
                    section_path=section_path.copy(),
                    chunk_type=current_type,
                    text=chunk_text,
                    pdf_sha256=config.pdf_sha256,
                    text_rerank=text_rerank,
                ))
            current_content = []
            current_chars = 0
            current_type = ChunkType.PARAGRAPH

    for block in blocks:
        block_type = block['type']
        block_text = block['text']
        block_chars = len(block_text)

        # Handle headings
        if block_type == 'heading':
            # Flush previous content
            flush_chunk()

            # Update section path
            level = block.get('level', 1)
            heading_text = block_text.lstrip('#').strip()

            # Trim section path to parent level
            section_path = section_path[:level - 1]
            section_path.append(heading_text)

            # Start new chunk with heading
            if config.preserve_headings:
                current_content = [block_text]
                current_chars = block_chars
                current_type = ChunkType.HEADING
            continue

        # Handle tables
        if block_type == 'table':
            flush_chunk()

            if config.preserve_tables:
                # Keep table as single chunk if small enough
                if block_chars <= config.max_chunk_chars:
                    chunk_id = generate_chunk_id(
                        pdf_stem=pdf_stem,
                        pdf_sha256=config.pdf_sha256,
                        page_span=[],
                        section_path=section_path.copy(),
                        text=block_text,
                    )
                    text_rerank = None
                    if config.generate_rerank_text:
                        text_rerank = _generate_rerank_text(
                            block_text, section_path.copy(), ChunkType.TABLE
                        )
                    chunks.append(Chunk(
                        chunk_id=chunk_id,
                        source_pdf=source_pdf,
                        section_path=section_path.copy(),
                        chunk_type=ChunkType.TABLE,
                        text=block_text,
                        pdf_sha256=config.pdf_sha256,
                        text_rerank=text_rerank,
                    ))
                else:
                    # Split large table by rows
                    table_chunks = _split_table(
                        block_text,
                        config.max_chunk_chars,
                        config.table_max_rows_per_chunk,
                    )
                    for tc in table_chunks:
                        chunk_id = generate_chunk_id(
                            pdf_stem=pdf_stem,
                            pdf_sha256=config.pdf_sha256,
                            page_span=[],
                            section_path=section_path.copy(),
                            text=tc,
                        )
                        text_rerank = None
                        if config.generate_rerank_text:
                            text_rerank = _generate_rerank_text(
                                tc, section_path.copy(), ChunkType.TABLE
                            )
                        chunks.append(Chunk(
                            chunk_id=chunk_id,
                            source_pdf=source_pdf,
                            section_path=section_path.copy(),
                            chunk_type=ChunkType.TABLE,
                            text=tc,
                            pdf_sha256=config.pdf_sha256,
                            text_rerank=text_rerank,
                        ))
            continue

        # Handle lists
        if block_type == 'list':
            # Add to current chunk if fits
            if current_chars + block_chars > config.max_chunk_chars:
                flush_chunk()

            current_content.append(block_text)
            current_chars += block_chars
            current_type = ChunkType.LIST if not current_content else current_type
            continue

        # Handle paragraphs
        if block_chars > config.max_chunk_chars:
            # Large paragraph: split by sentences
            flush_chunk()
            para_chunks = _split_paragraph(block_text, config.max_chunk_chars, config.overlap_chars)
            for pc in para_chunks:
                chunk_id = generate_chunk_id(
                    pdf_stem=pdf_stem,
                    pdf_sha256=config.pdf_sha256,
                    page_span=[],
                    section_path=section_path.copy(),
                    text=pc,
                )
                text_rerank = None
                if config.generate_rerank_text:
                    text_rerank = _generate_rerank_text(
                        pc, section_path.copy(), ChunkType.PARAGRAPH
                    )
                chunks.append(Chunk(
                    chunk_id=chunk_id,
                    source_pdf=source_pdf,
                    section_path=section_path.copy(),
                    chunk_type=ChunkType.PARAGRAPH,
                    text=pc,
                    pdf_sha256=config.pdf_sha256,
                    text_rerank=text_rerank,
                ))
        elif current_chars + block_chars > config.max_chunk_chars:
            # Would exceed limit: flush and start new
            flush_chunk()
            current_content = [block_text]
            current_chars = block_chars
        else:
            # Add to current
            current_content.append(block_text)
            current_chars += block_chars

    # Final flush
    flush_chunk()

    return chunks


def _fixed_size_chunk(
    text: str,
    source_pdf: str,
    config: ChunkingConfig,
) -> list[Chunk]:
    """
    Simple fixed-size chunking with overlap.
    """
    chunks = []
    pdf_stem = source_pdf.replace('.pdf', '').replace('.PDF', '')

    # Split by sentences for cleaner breaks
    sentences = re.split(r'(?<=[.!?])\s+', text)

    current_chunk = []
    current_chars = 0

    for sentence in sentences:
        sentence_chars = len(sentence)

        if current_chars + sentence_chars > config.max_chunk_chars and current_chunk:
            # Create chunk
            chunk_text = ' '.join(current_chunk)
            chunk_id = generate_chunk_id(
                pdf_stem=pdf_stem,
                pdf_sha256=config.pdf_sha256,
                page_span=[],
                section_path=[],
                text=chunk_text,
            )
            text_rerank = None
            if config.generate_rerank_text:
                text_rerank = _generate_rerank_text(chunk_text, [], ChunkType.PARAGRAPH)
            chunks.append(Chunk(
                chunk_id=chunk_id,
                source_pdf=source_pdf,
                chunk_type=ChunkType.PARAGRAPH,
                text=chunk_text,
                pdf_sha256=config.pdf_sha256,
                text_rerank=text_rerank,
            ))

            # Start new chunk with overlap
            overlap_chars = 0
            overlap_sentences = []
            for s in reversed(current_chunk):
                if overlap_chars + len(s) < config.overlap_chars:
                    overlap_sentences.insert(0, s)
                    overlap_chars += len(s)
                else:
                    break

            current_chunk = overlap_sentences + [sentence]
            current_chars = overlap_chars + sentence_chars
        else:
            current_chunk.append(sentence)
            current_chars += sentence_chars

    # Final chunk
    if current_chunk:
        chunk_text = ' '.join(current_chunk)
        if len(chunk_text) >= config.min_chunk_chars:
            chunk_id = generate_chunk_id(
                pdf_stem=pdf_stem,
                pdf_sha256=config.pdf_sha256,
                page_span=[],
                section_path=[],
                text=chunk_text,
            )
            text_rerank = None
            if config.generate_rerank_text:
                text_rerank = _generate_rerank_text(chunk_text, [], ChunkType.PARAGRAPH)
            chunks.append(Chunk(
                chunk_id=chunk_id,
                source_pdf=source_pdf,
                chunk_type=ChunkType.PARAGRAPH,
                text=chunk_text,
                pdf_sha256=config.pdf_sha256,
                text_rerank=text_rerank,
            ))

    return chunks


def _parse_blocks(text: str) -> list[dict]:
    """
    Parse markdown text into structural blocks.
    """
    blocks = []
    lines = text.split('\n')
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # Empty line
        if not stripped:
            i += 1
            continue

        # Heading
        if stripped.startswith('#'):
            level = len(stripped) - len(stripped.lstrip('#'))
            blocks.append({
                'type': 'heading',
                'level': level,
                'text': stripped,
            })
            i += 1
            continue

        # Table (starts with |)
        if '|' in stripped and (stripped.startswith('|') or re.match(r'^[\w\s]+\|', stripped)):
            table_lines = [stripped]
            i += 1
            while i < len(lines):
                next_line = lines[i].strip()
                if '|' in next_line:
                    table_lines.append(next_line)
                    i += 1
                else:
                    break
            blocks.append({
                'type': 'table',
                'text': '\n'.join(table_lines),
            })
            continue

        # List (starts with -, *, +, or number.)
        if re.match(r'^[-*+]|\d+\.', stripped):
            list_lines = [stripped]
            i += 1
            while i < len(lines):
                next_line = lines[i].strip()
                if re.match(r'^[-*+]|\d+\.', next_line) or (next_line and next_line.startswith('  ')):
                    list_lines.append(next_line)
                    i += 1
                elif not next_line:
                    i += 1
                    break
                else:
                    break
            blocks.append({
                'type': 'list',
                'text': '\n'.join(list_lines),
            })
            continue

        # Regular paragraph
        para_lines = [stripped]
        i += 1
        while i < len(lines):
            next_line = lines[i].strip()
            if not next_line or next_line.startswith('#') or next_line.startswith('|') or re.match(r'^[-*+]|\d+\.', next_line):
                break
            para_lines.append(next_line)
            i += 1

        blocks.append({
            'type': 'paragraph',
            'text': ' '.join(para_lines),
        })

    return blocks


def _split_table(table_text: str, max_chars: int, max_rows: int) -> list[str]:
    """
    Split a large table into smaller chunks, preserving header row.
    """
    lines = table_text.strip().split('\n')
    if len(lines) < 3:
        return [table_text]

    # First two lines are header and separator
    header = lines[0]
    separator = lines[1] if '---' in lines[1] or '|' in lines[1] else None

    header_lines = [header]
    if separator:
        header_lines.append(separator)
        data_lines = lines[2:]
    else:
        data_lines = lines[1:]

    header_text = '\n'.join(header_lines)
    header_chars = len(header_text)

    chunks = []
    current_rows = []
    current_chars = header_chars

    for row in data_lines:
        row_chars = len(row) + 1  # +1 for newline

        if (current_chars + row_chars > max_chars or len(current_rows) >= max_rows) and current_rows:
            chunk_text = header_text + '\n' + '\n'.join(current_rows)
            chunks.append(chunk_text)
            current_rows = [row]
            current_chars = header_chars + row_chars
        else:
            current_rows.append(row)
            current_chars += row_chars

    if current_rows:
        chunk_text = header_text + '\n' + '\n'.join(current_rows)
        chunks.append(chunk_text)

    return chunks


def _split_paragraph(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """
    Split a large paragraph by sentences with overlap.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current = []
    current_chars = 0

    for sentence in sentences:
        s_chars = len(sentence)

        if current_chars + s_chars > max_chars and current:
            chunks.append(' '.join(current))

            # Overlap
            overlap = []
            o_chars = 0
            for s in reversed(current):
                if o_chars + len(s) < overlap_chars:
                    overlap.insert(0, s)
                    o_chars += len(s)
                else:
                    break

            current = overlap + [sentence]
            current_chars = o_chars + s_chars
        else:
            current.append(sentence)
            current_chars += s_chars

    if current:
        chunks.append(' '.join(current))

    return chunks


def _fallback_chunk(
    text: str,
    source_pdf: str,
    config: ChunkingConfig,
) -> list[Chunk]:
    """
    Fallback chunking when structure-aware parsing fails.

    Creates simple size-based chunks to ensure we never return empty.
    """
    chunks = []
    pdf_stem = source_pdf.replace('.pdf', '').replace('.PDF', '')

    # If text is small enough, return as single chunk
    if len(text) <= config.max_chunk_chars:
        chunk_text = text.strip()
        section_path = ["Document"]
        chunk_id = generate_chunk_id(
            pdf_stem=pdf_stem,
            pdf_sha256=config.pdf_sha256,
            page_span=[],
            section_path=section_path,
            text=chunk_text,
        )
        text_rerank = None
        if config.generate_rerank_text:
            text_rerank = _generate_rerank_text(chunk_text, section_path, ChunkType.PARAGRAPH)
        chunks.append(Chunk(
            chunk_id=chunk_id,
            source_pdf=source_pdf,
            section_path=section_path,
            chunk_type=ChunkType.PARAGRAPH,
            text=chunk_text,
            pdf_sha256=config.pdf_sha256,
            text_rerank=text_rerank,
        ))
        return chunks

    # Otherwise, split by fixed size with overlap
    return _fixed_size_chunk(text, source_pdf, config)
