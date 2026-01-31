"""Confidence scoring for extracted PDF content quality."""

import re
import unicodedata
from typing import Any, Optional
from dataclasses import dataclass, field
from pydantic import BaseModel
from loguru import logger


class ConfidenceThresholds(BaseModel):
    """Configurable thresholds for confidence scoring."""
    min_confidence: float = 0.55
    alpha_ratio_min: float = 0.70
    garbage_rate_max: float = 0.10
    avg_line_length_min: float = 20.0
    repeated_line_rate_max: float = 0.15
    min_char_count: int = 100


@dataclass
class ConfidenceReport:
    """Detailed confidence report for extracted content."""
    # Overall score (0-1)
    confidence: float = 0.0

    # Individual metrics
    extracted_char_count: int = 0
    alpha_ratio: float = 0.0
    avg_line_length: float = 0.0
    repeated_line_rate: float = 0.0
    table_presence: bool = False
    garbage_rate: float = 0.0
    page_coverage: float = 0.0

    # Derived scores (0-1)
    char_count_score: float = 0.0
    alpha_score: float = 0.0
    line_length_score: float = 0.0
    repetition_score: float = 0.0
    garbage_score: float = 0.0

    # Diagnostics
    needs_ocr: bool = False
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def compute_confidence(
    md_text: str,
    json_obj: Optional[dict[str, Any]] = None,
    meta: Optional[Any] = None,
    thresholds: Optional[ConfidenceThresholds] = None,
) -> ConfidenceReport:
    """
    Compute confidence score for extracted content quality.

    Uses multiple heuristics to assess extraction quality:
    - Character count (very low = likely failed)
    - Alpha ratio (proportion of letters vs garbage)
    - Average line length (too short = fragmented)
    - Repeated line rate (high = header/footer pollution)
    - Garbage rate (non-printable characters)
    - Page coverage (chars per page)

    Args:
        md_text: Extracted markdown text
        json_obj: Optional JSON structure with metadata
        meta: Optional metadata object from converter
        thresholds: Optional custom thresholds

    Returns:
        ConfidenceReport with detailed metrics and overall score
    """
    if thresholds is None:
        thresholds = ConfidenceThresholds()

    report = ConfidenceReport()

    if not md_text:
        report.reasons.append("Empty text content")
        report.needs_ocr = True
        return report

    # 1. Character count
    report.extracted_char_count = len(md_text)
    if report.extracted_char_count < thresholds.min_char_count:
        report.char_count_score = report.extracted_char_count / thresholds.min_char_count
        report.reasons.append(f"Very low character count: {report.extracted_char_count}")
    else:
        report.char_count_score = min(1.0, report.extracted_char_count / 1000)

    # 2. Alpha ratio (letters vs total)
    alpha_count = sum(1 for c in md_text if c.isalpha())
    alnum_count = sum(1 for c in md_text if c.isalnum())
    printable_count = sum(1 for c in md_text if c.isprintable())

    if printable_count > 0:
        report.alpha_ratio = alpha_count / printable_count
    else:
        report.alpha_ratio = 0

    if report.alpha_ratio < thresholds.alpha_ratio_min:
        report.alpha_score = report.alpha_ratio / thresholds.alpha_ratio_min
        report.reasons.append(f"Low alpha ratio: {report.alpha_ratio:.2%}")
    else:
        report.alpha_score = 1.0

    # 3. Average line length
    lines = [l for l in md_text.split('\n') if l.strip()]
    if lines:
        total_chars = sum(len(l) for l in lines)
        report.avg_line_length = total_chars / len(lines)
    else:
        report.avg_line_length = 0

    if report.avg_line_length < thresholds.avg_line_length_min:
        report.line_length_score = report.avg_line_length / thresholds.avg_line_length_min
        report.reasons.append(f"Short avg line length: {report.avg_line_length:.1f}")
    else:
        report.line_length_score = min(1.0, report.avg_line_length / 60)

    # 4. Repeated line rate
    if lines:
        unique_lines = set(l.strip().lower() for l in lines if len(l.strip()) > 5)
        if len(lines) > 0:
            report.repeated_line_rate = 1 - (len(unique_lines) / len(lines))
        else:
            report.repeated_line_rate = 0
    else:
        report.repeated_line_rate = 0

    if report.repeated_line_rate > thresholds.repeated_line_rate_max:
        report.repetition_score = 1 - (report.repeated_line_rate - thresholds.repeated_line_rate_max)
        report.warnings.append(f"High repeated line rate: {report.repeated_line_rate:.2%}")
    else:
        report.repetition_score = 1.0

    # 5. Garbage rate (non-printable, weird unicode)
    garbage_count = 0
    for char in md_text:
        if not char.isprintable() and char not in '\n\t\r':
            garbage_count += 1
        elif char.isprintable():
            # Check for replacement characters and weird unicode
            category = unicodedata.category(char)
            if category in ('Co', 'Cn', 'Cs'):  # Private use, unassigned, surrogate
                garbage_count += 1

    if len(md_text) > 0:
        report.garbage_rate = garbage_count / len(md_text)
    else:
        report.garbage_rate = 0

    if report.garbage_rate > thresholds.garbage_rate_max:
        report.garbage_score = 1 - (report.garbage_rate - thresholds.garbage_rate_max) * 10
        report.reasons.append(f"High garbage rate: {report.garbage_rate:.2%}")
    else:
        report.garbage_score = 1.0

    # 6. Table presence (bonus for detected tables)
    report.table_presence = bool(
        re.search(r'\|.*\|', md_text) or
        (json_obj and json_obj.get('tables'))
    )

    # 7. Page coverage
    pages = 1
    if meta and hasattr(meta, 'pages') and meta.pages > 0:
        pages = meta.pages
    elif json_obj and 'pages' in json_obj:
        pages = len(json_obj['pages']) or 1

    chars_per_page = report.extracted_char_count / pages
    # Expect ~2000-4000 chars per page for typical documents
    expected_min = 500
    if chars_per_page < expected_min:
        report.page_coverage = chars_per_page / expected_min
        report.reasons.append(f"Low chars per page: {chars_per_page:.0f}")
    else:
        report.page_coverage = min(1.0, chars_per_page / 2000)

    # Calculate overall confidence
    weights = {
        'char_count': 0.15,
        'alpha': 0.25,
        'line_length': 0.15,
        'repetition': 0.10,
        'garbage': 0.20,
        'coverage': 0.15,
    }

    report.confidence = (
        weights['char_count'] * max(0, min(1, report.char_count_score)) +
        weights['alpha'] * max(0, min(1, report.alpha_score)) +
        weights['line_length'] * max(0, min(1, report.line_length_score)) +
        weights['repetition'] * max(0, min(1, report.repetition_score)) +
        weights['garbage'] * max(0, min(1, report.garbage_score)) +
        weights['coverage'] * max(0, min(1, report.page_coverage))
    )

    # HARD GARBAGE DETECTION: Force low confidence for extreme cases
    # If alpha_ratio is extremely low OR avg_line_length is absurdly high
    is_hard_garbage = (
        report.alpha_ratio < 0.08 or
        report.avg_line_length > 400
    )

    if is_hard_garbage:
        report.confidence = min(report.confidence, 0.30)
        report.needs_ocr = True
        report.reasons.append(
            f"Hard garbage: alpha_ratio={report.alpha_ratio:.2%}, "
            f"avg_line_length={report.avg_line_length:.0f}"
        )

    # Determine if OCR is needed
    if not report.needs_ocr:
        report.needs_ocr = report.confidence < thresholds.min_confidence

    if report.needs_ocr:
        report.reasons.append(f"Confidence {report.confidence:.2f} below threshold {thresholds.min_confidence}")

    logger.debug(
        f"Confidence: {report.confidence:.2f} "
        f"(alpha={report.alpha_ratio:.2f}, garbage={report.garbage_rate:.2%}, "
        f"needs_ocr={report.needs_ocr})"
    )

    return report


def quick_confidence_check(md_text: str) -> float:
    """
    Quick confidence check for early bailout.

    Returns a rough confidence score (0-1) without detailed analysis.
    """
    if not md_text:
        return 0.0

    if len(md_text) < 50:
        return 0.1

    # Quick alpha ratio
    alpha = sum(1 for c in md_text[:1000] if c.isalpha())
    printable = sum(1 for c in md_text[:1000] if c.isprintable())

    if printable == 0:
        return 0.1

    alpha_ratio = alpha / printable

    if alpha_ratio < 0.5:
        return 0.3

    if alpha_ratio < 0.7:
        return 0.5

    return 0.7 + (alpha_ratio - 0.7)


def is_scanned_pdf(md_text: str, meta: Optional[Any] = None) -> bool:
    """
    Heuristic to detect if PDF was likely scanned (image-based).

    Scanned PDFs typically have:
    - Very little or no text
    - Many short fragmented lines
    - High garbage rate from OCR artifacts
    """
    if not md_text or len(md_text) < 100:
        return True

    # Check for very short average line length
    lines = [l for l in md_text.split('\n') if l.strip()]
    if not lines:
        return True

    avg_len = sum(len(l) for l in lines) / len(lines)
    if avg_len < 15:
        return True

    # Check for high proportion of single-character lines
    short_lines = sum(1 for l in lines if len(l.strip()) < 3)
    if short_lines / len(lines) > 0.3:
        return True

    return False
