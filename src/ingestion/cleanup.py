"""Text cleanup module for removing artifacts from extracted PDF text."""

import re
from typing import Optional
from dataclasses import dataclass
from collections import Counter
from loguru import logger


@dataclass
class CleanupStats:
    """Statistics from cleanup process."""
    original_chars: int = 0
    cleaned_chars: int = 0
    headers_removed: int = 0
    footers_removed: int = 0
    page_numbers_removed: int = 0
    dehyphenations: int = 0
    whitespace_normalized: bool = False


def cleanup_text(
    text: str,
    page_boundaries: Optional[list[int]] = None,
    remove_headers_footers: bool = True,
    remove_page_numbers: bool = True,
    dehyphenate: bool = True,
    normalize_whitespace: bool = True,
    min_header_frequency: float = 0.5,
    preserve_tables: bool = True,
) -> tuple[str, CleanupStats]:
    """
    Clean extracted PDF text by removing common artifacts.

    Args:
        text: Raw extracted text
        page_boundaries: Optional list of line numbers where pages start
        remove_headers_footers: Remove repeated header/footer lines
        remove_page_numbers: Remove page number patterns
        dehyphenate: Rejoin hyphenated words across line breaks
        normalize_whitespace: Normalize spaces and blank lines
        min_header_frequency: Minimum frequency (0-1) for header/footer detection
        preserve_tables: Preserve markdown table formatting

    Returns:
        Tuple of (cleaned_text, cleanup_stats)
    """
    stats = CleanupStats(original_chars=len(text))

    if not text:
        return text, stats

    # Check if original has meaningful content
    original_non_whitespace = len(text.strip())

    lines = text.split('\n')
    original_line_count = len([l for l in lines if l.strip()])

    # Detect and protect table blocks
    table_ranges = []
    if preserve_tables:
        table_ranges = _find_table_ranges(lines)
        logger.debug(f"Found {len(table_ranges)} table blocks to preserve")

    # Step 1: Remove headers and footers
    if remove_headers_footers:
        lines, removed = _remove_headers_footers(
            lines,
            page_boundaries,
            min_header_frequency,
            table_ranges,
        )
        stats.headers_removed = removed
        stats.footers_removed = removed  # Combined count
        logger.debug(f"Removed {removed} header/footer lines")

    # Step 2: Remove page numbers
    if remove_page_numbers:
        lines, removed = _remove_page_numbers(lines, table_ranges)
        stats.page_numbers_removed = removed
        logger.debug(f"Removed {removed} page number lines")

    # Rejoin text
    text = '\n'.join(lines)

    # Step 3: Dehyphenate
    if dehyphenate:
        text, count = _dehyphenate(text)
        stats.dehyphenations = count
        logger.debug(f"Dehyphenated {count} words")

    # Step 4: Normalize whitespace (but protect table lines)
    if normalize_whitespace:
        text = _normalize_whitespace_safe(text, preserve_tables)
        stats.whitespace_normalized = True

    # GUARDRAIL: Never delete entire document if original had content
    cleaned_non_whitespace = len(text.strip())
    if original_non_whitespace > 0 and cleaned_non_whitespace == 0:
        logger.warning("Cleanup would delete all content; falling back to minimal cleanup")
        # Fallback: just do minimal normalization on original
        text = _minimal_normalize(text)
        stats.cleaned_chars = len(text)
        return text, stats

    stats.cleaned_chars = len(text)
    reduction = (1 - stats.cleaned_chars / max(stats.original_chars, 1)) * 100
    logger.info(
        f"Cleanup complete: {stats.original_chars} -> {stats.cleaned_chars} chars "
        f"({reduction:.1f}% reduction)"
    )

    return text, stats


def _minimal_normalize(text: str) -> str:
    """Minimal normalization that preserves content."""
    # Just strip trailing whitespace and collapse excessive blank lines
    lines = [line.rstrip() for line in text.split('\n')]
    text = '\n'.join(lines)
    text = re.sub(r'\n{4,}', '\n\n\n', text)
    return text.strip()


def _find_table_ranges(lines: list[str]) -> list[tuple[int, int]]:
    """
    Find line ranges that contain markdown tables.

    Returns list of (start_line, end_line) tuples.
    """
    ranges = []
    in_table = False
    start = 0

    for i, line in enumerate(lines):
        stripped = line.strip()
        # Table line: contains | and possibly - for separator
        is_table_line = '|' in stripped and (
            stripped.startswith('|') or
            stripped.endswith('|') or
            re.match(r'^[\|\s\-:]+$', stripped)
        )

        if is_table_line and not in_table:
            in_table = True
            start = i
        elif not is_table_line and in_table:
            ranges.append((start, i))
            in_table = False

    if in_table:
        ranges.append((start, len(lines)))

    return ranges


def _is_in_table(line_idx: int, table_ranges: list[tuple[int, int]]) -> bool:
    """Check if a line index is within a table range."""
    for start, end in table_ranges:
        if start <= line_idx < end:
            return True
    return False


def _is_page_number_like(line: str) -> bool:
    """Check if a line looks like a page number."""
    stripped = line.strip()
    # Common page number patterns
    patterns = [
        r'^\d{1,4}$',  # Just a number
        r'^[-–—]\s*\d{1,4}\s*[-–—]$',  # - 1 -
        r'^[\[\(]\s*\d{1,4}\s*[\]\)]$',  # [1] or (1)
        r'^page\s+\d{1,4}$',  # Page 1
        r'^p\.?\s*\d{1,4}$',  # P. 1 or P 1
        r'^\d{1,4}\s+of\s+\d{1,4}$',  # 1 of 10
        r'^page\s+\d{1,4}\s+of\s+\d{1,4}$',  # Page 1 of 10
    ]
    for p in patterns:
        if re.match(p, stripped, re.IGNORECASE):
            return True
    return False


def _is_header_like(line: str) -> bool:
    """Check if a line looks like a typical header/footer."""
    stripped = line.strip()
    if not stripped:
        return False

    # Short, all-caps lines
    if len(stripped) <= 60 and stripped.isupper():
        return True

    # Contains "Page" + digits
    if re.search(r'\bpage\s+\d+', stripped, re.IGNORECASE):
        return True

    # Contains common footer patterns
    footer_patterns = [
        r'confidential',
        r'proprietary',
        r'copyright\s*©?',
        r'all\s+rights\s+reserved',
        r'^\s*-\s*\d+\s*-\s*$',
    ]
    for p in footer_patterns:
        if re.search(p, stripped, re.IGNORECASE):
            return True

    return False


def _remove_headers_footers(
    lines: list[str],
    page_boundaries: Optional[list[int]],
    min_frequency: float,
    table_ranges: list[tuple[int, int]],
) -> tuple[list[str], int]:
    """
    Remove repeated header/footer lines.

    Detects lines that appear frequently at page boundaries.
    Uses stricter rules to avoid removing body content.
    """
    if len(lines) < 10:
        return lines, 0

    # Count line frequencies (only short lines)
    line_counts = Counter()
    line_original = {}  # Map normalized -> original stripped
    for line in lines:
        stripped = line.strip()
        # Only consider short lines as potential headers/footers
        if stripped and len(stripped) <= 80:
            # Normalize for comparison (replace digits with N)
            normalized = re.sub(r'\d+', 'N', stripped.lower())
            line_counts[normalized] += 1
            if normalized not in line_original:
                line_original[normalized] = stripped

    # Estimate page count
    total_pages = max(1, len(page_boundaries) if page_boundaries else len(lines) // 40)

    # For short documents (< 3 pages), be very strict
    is_short_doc = total_pages < 3

    # Calculate threshold for repetition
    threshold = total_pages * min_frequency

    # Identify candidates for removal
    to_remove = set()
    for normalized, count in line_counts.items():
        original = line_original.get(normalized, normalized)

        # Must appear at least 3 times
        if count < 3:
            continue

        # Must meet frequency threshold
        if count < threshold:
            continue

        # For short documents, only remove if it looks like header/page number
        if is_short_doc:
            if not (_is_page_number_like(original) or _is_header_like(original)):
                continue

        to_remove.add(normalized)

    # Safety: don't remove more than 40% of non-empty lines
    # (increased from 30% to handle legitimate repeated headers)
    non_empty_count = sum(1 for l in lines if l.strip())
    max_removals = int(non_empty_count * 0.40)

    # Count how many would be removed
    potential_removals = 0
    for i, line in enumerate(lines):
        if _is_in_table(i, table_ranges):
            continue
        stripped = line.strip()
        if stripped:
            normalized = re.sub(r'\d+', 'N', stripped.lower())
            if normalized in to_remove:
                potential_removals += 1

    if potential_removals > max_removals:
        logger.debug(f"Skipping overly-aggressive header/footer removal ({potential_removals} > {max_removals})")
        return lines, 0

    # Remove identified lines
    removed = 0
    cleaned = []
    for i, line in enumerate(lines):
        if _is_in_table(i, table_ranges):
            cleaned.append(line)
            continue

        stripped = line.strip()
        if stripped:
            normalized = re.sub(r'\d+', 'N', stripped.lower())
            if normalized in to_remove:
                removed += 1
                continue

        cleaned.append(line)

    return cleaned, removed


def _remove_page_numbers(
    lines: list[str],
    table_ranges: list[tuple[int, int]],
) -> tuple[list[str], int]:
    """
    Remove standalone page number lines.

    Matches patterns like:
    - "1", "12", "123"
    - "Page 1", "Page 12"
    - "- 1 -", "[ 1 ]"
    - "1 of 10", "Page 1 of 10"
    """
    page_num_patterns = [
        r'^\s*\d{1,4}\s*$',  # Just a number
        r'^\s*[-–—]\s*\d{1,4}\s*[-–—]\s*$',  # - 1 -
        r'^\s*[\[\(]\s*\d{1,4}\s*[\]\)]\s*$',  # [1] or (1)
        r'^\s*page\s+\d{1,4}\s*$',  # Page 1
        r'^\s*p\.?\s*\d{1,4}\s*$',  # P. 1 or P 1
        r'^\s*\d{1,4}\s+of\s+\d{1,4}\s*$',  # 1 of 10
        r'^\s*page\s+\d{1,4}\s+of\s+\d{1,4}\s*$',  # Page 1 of 10
    ]
    combined_pattern = '|'.join(f'({p})' for p in page_num_patterns)
    regex = re.compile(combined_pattern, re.IGNORECASE)

    removed = 0
    cleaned = []
    for i, line in enumerate(lines):
        if _is_in_table(i, table_ranges):
            cleaned.append(line)
            continue

        if regex.match(line.strip()):
            removed += 1
            continue

        cleaned.append(line)

    return cleaned, removed


def _dehyphenate(text: str) -> tuple[str, int]:
    """
    Rejoin words that were hyphenated across line breaks.

    Handles patterns like "exam-\nple" -> "example"
    """
    # Pattern: word ending with hyphen at end of line, followed by lowercase continuation
    pattern = r'(\w+)-\n\s*([a-z])'

    count = 0

    def replace(match):
        nonlocal count
        count += 1
        return match.group(1) + match.group(2)

    result = re.sub(pattern, replace, text)
    return result, count


def _normalize_whitespace_safe(text: str, preserve_tables: bool) -> str:
    """
    Normalize whitespace in text, preserving table formatting.

    - Collapse multiple spaces to single space (except in tables)
    - Collapse multiple blank lines to max 2
    - Strip trailing whitespace
    """
    lines = text.split('\n')

    # Find table ranges
    table_ranges = _find_table_ranges(lines) if preserve_tables else []

    normalized_lines = []
    for i, line in enumerate(lines):
        # Check if line is in a table
        in_table = _is_in_table(i, table_ranges)

        if in_table:
            # For table lines, only strip trailing whitespace
            normalized_lines.append(line.rstrip())
        else:
            # For non-table lines, collapse multiple spaces
            normalized = re.sub(r'[^\S\n]+', ' ', line)
            normalized_lines.append(normalized.rstrip())

    text = '\n'.join(normalized_lines)

    # Collapse multiple blank lines to max 2
    text = re.sub(r'\n{4,}', '\n\n\n', text)

    # Strip leading/trailing whitespace from whole text
    text = text.strip()

    return text


def _normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace in text (legacy function, calls safe version).
    """
    return _normalize_whitespace_safe(text, preserve_tables=True)


def cleanup_for_chunking(text: str) -> str:
    """
    Lighter cleanup specifically for pre-chunking.

    Preserves more structure than full cleanup.
    """
    # Just normalize whitespace and remove obvious garbage
    text = re.sub(r'[^\S\n]+', ' ', text)
    text = re.sub(r'\n{4,}', '\n\n', text)

    # Remove lines that are just punctuation or very short
    lines = []
    for line in text.split('\n'):
        stripped = line.strip()
        if len(stripped) <= 2 and not stripped.isalnum():
            continue
        lines.append(line)

    return '\n'.join(lines)
