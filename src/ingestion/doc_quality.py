"""
OCR-aware document quality detection for LocalRAG++.

Computes page-level and document-level text quality features to classify
extractability conditions in PDF documents. Uses lightweight deterministic
heuristics -- no heavy dependencies or internet required.

Page-level quality classes:
    - digital_clean: well-extracted born-digital text
    - digital_noisy: extracted but garbled / noisy text
    - low_text: very little text extracted (near-empty page)
    - likely_scanned: pattern consistent with scanned/image-based page
    - mixed_or_uncertain: does not clearly fit other classes

Document-level quality classes:
    - digital_clean: majority of pages are clean digital
    - digital_noisy: significant noise across pages
    - mixed_quality: heterogeneous page quality
    - mostly_scanned: majority of pages appear scanned
    - poor_extractability: very low text yield overall
"""

from __future__ import annotations

import csv
import json
import math
import re
import string
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from statistics import mean, median
from typing import Optional

from loguru import logger


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Tokens that commonly appear in OCR confusion (single-char garbage, ligature
# fragments, etc.)
_OCR_CONFUSION_PATTERN = re.compile(
    r"[|}{~`^\\]{2,}"  # runs of bracket/pipe/tilde chars
    r"|[\ufffd\ufffe\uffff]"  # Unicode replacement chars
    r"|[!@#$%^&*]{3,}"  # long runs of symbols
)

_REPEATED_CHAR_PATTERN = re.compile(r"([^\-=|_ \n])\1{4,}")  # same char repeated 5+ times, excluding table chars


# ---------------------------------------------------------------------------
# Page-level feature extraction
# ---------------------------------------------------------------------------

@dataclass
class PageQualityFeatures:
    """Structured text-quality features for a single page."""

    page_number: int = 0
    source_pdf: str = ""

    # Raw counts
    extracted_char_count: int = 0
    token_count: int = 0
    line_count: int = 0

    # Ratios (0-1)
    whitespace_ratio: float = 0.0
    alnum_ratio: float = 0.0
    alpha_ratio: float = 0.0
    digit_ratio: float = 0.0
    punctuation_ratio: float = 0.0
    uppercase_ratio: float = 0.0
    non_ascii_ratio: float = 0.0

    # Token-level stats
    unique_token_ratio: float = 0.0
    avg_token_length: float = 0.0
    very_short_token_ratio: float = 0.0  # tokens of length <= 1
    long_token_ratio: float = 0.0  # tokens of length >= 20

    # Line-level stats
    empty_line_ratio: float = 0.0

    # Pattern detectors
    repeated_char_runs: int = 0
    suspicious_symbol_ratio: float = 0.0

    # Diversity proxy (bigram-based entropy estimate)
    entropy_proxy: float = 0.0

    # Derived flags
    near_empty: bool = False
    low_text: bool = False
    noisy_text: bool = False

    # Classification outputs (set by classify_page_quality)
    page_quality_class: str = ""
    page_quality_score: float = 0.0


def analyze_page_text(
    text: str,
    page_number: int = 0,
    source_pdf: str = "",
) -> PageQualityFeatures:
    """
    Compute text-quality features for a single page of extracted text.

    Args:
        text: Extracted text content for one page.
        page_number: 1-based page number.
        source_pdf: Source PDF filename for traceability.

    Returns:
        PageQualityFeatures with all computed metrics.
    """
    f = PageQualityFeatures(
        page_number=page_number,
        source_pdf=source_pdf,
    )

    if not text:
        f.near_empty = True
        f.low_text = True
        return f

    f.extracted_char_count = len(text)

    # --- Character-level ratios ---
    ws_count = sum(1 for c in text if c.isspace())
    alnum_count = sum(1 for c in text if c.isalnum())
    alpha_count = sum(1 for c in text if c.isalpha())
    digit_count = sum(1 for c in text if c.isdigit())
    punct_count = sum(1 for c in text if c in string.punctuation)
    upper_count = sum(1 for c in text if c.isupper())
    non_ascii_count = sum(1 for c in text if ord(c) > 127)

    n = len(text)
    f.whitespace_ratio = ws_count / n
    f.alnum_ratio = alnum_count / n
    f.alpha_ratio = alpha_count / n
    f.digit_ratio = digit_count / n
    f.punctuation_ratio = punct_count / n
    f.uppercase_ratio = upper_count / max(alpha_count, 1)
    f.non_ascii_ratio = non_ascii_count / n

    # --- Token-level stats ---
    tokens = text.split()
    f.token_count = len(tokens)

    if tokens:
        unique_tokens = set(t.lower() for t in tokens)
        f.unique_token_ratio = len(unique_tokens) / len(tokens)
        lengths = [len(t) for t in tokens]
        f.avg_token_length = sum(lengths) / len(lengths)
        f.very_short_token_ratio = sum(1 for l in lengths if l <= 1) / len(tokens)
        f.long_token_ratio = sum(1 for l in lengths if l >= 20) / len(tokens)

    # --- Line-level stats ---
    lines = text.split("\n")
    f.line_count = len(lines)
    if lines:
        empty_lines = sum(1 for l in lines if not l.strip())
        f.empty_line_ratio = empty_lines / len(lines)

    # --- Pattern detectors ---
    f.repeated_char_runs = len(_REPEATED_CHAR_PATTERN.findall(text))

    # Suspicious symbols: long runs of non-word chars (OCR noise signature)
    suspicious_matches = _OCR_CONFUSION_PATTERN.findall(text)
    suspicious_chars = sum(len(m) for m in suspicious_matches)
    f.suspicious_symbol_ratio = suspicious_chars / max(n, 1)

    # --- Entropy proxy (character bigram diversity) ---
    if n >= 4:
        # Use character bigrams on a sample (first 2000 chars for speed)
        sample = text[:2000]
        bigrams = [sample[i : i + 2] for i in range(len(sample) - 1)]
        if bigrams:
            unique_bigrams = len(set(bigrams))
            f.entropy_proxy = unique_bigrams / len(bigrams)
    # entropy_proxy near 1.0 = highly diverse text, near 0 = repetitive

    # --- Derived flags ---
    f.near_empty = f.extracted_char_count < 30
    f.low_text = f.extracted_char_count < 100 or f.token_count < 15
    f.noisy_text = (
        f.suspicious_symbol_ratio > 0.05
        or (f.very_short_token_ratio > 0.4 and f.alpha_ratio < 0.35)
        or f.repeated_char_runs > 8
        or (f.alpha_ratio < 0.25 and f.extracted_char_count > 50)
    )

    return f


# ---------------------------------------------------------------------------
# Page-level quality classification
# ---------------------------------------------------------------------------

def classify_page_quality(features: PageQualityFeatures) -> PageQualityFeatures:
    """
    Assign a quality class and numeric score to a page based on its features.

    Classification rules (deterministic, transparent):

    1. near_empty or char_count < 30  -> likely_scanned
    2. low_text (< 100 chars or < 15 tokens) -> low_text
    3. noisy_text flags triggered -> digital_noisy
    4. alpha_ratio >= 0.4 AND avg_token_length in [2, 15]
       AND entropy_proxy >= 0.15  -> digital_clean
    5. otherwise -> mixed_or_uncertain

    Numeric score formula (0-1, higher = cleaner):
        score = 0.30 * alpha_ratio_norm
              + 0.20 * avg_token_len_norm
              + 0.20 * entropy_norm
              + 0.15 * (1 - suspicious_symbol_ratio * 10)
              + 0.15 * (1 - very_short_token_ratio)
        clamped to [0, 1]

    Args:
        features: PageQualityFeatures from analyze_page_text.

    Returns:
        Same features object with page_quality_class and page_quality_score set.
    """
    f = features

    # --- Numeric score ---
    # For empty/near-empty pages, score is 0
    if f.near_empty or f.extracted_char_count == 0:
        f.page_quality_score = 0.0
    else:
        alpha_norm = min(f.alpha_ratio / 0.6, 1.0)  # saturates at 60% alpha
        avg_tok_norm = min(max(f.avg_token_length - 1, 0) / 7.0, 1.0)  # sweet spot 1-8
        entropy_norm = min(f.entropy_proxy / 0.6, 1.0)  # saturates at 0.6
        suspicious_penalty = max(0.0, 1.0 - f.suspicious_symbol_ratio * 10)
        short_tok_penalty = max(0.0, 1.0 - f.very_short_token_ratio)

        score = (
            0.30 * alpha_norm
            + 0.20 * avg_tok_norm
            + 0.20 * entropy_norm
            + 0.15 * suspicious_penalty
            + 0.15 * short_tok_penalty
        )
        f.page_quality_score = max(0.0, min(1.0, score))

    # --- Quality class ---
    if f.near_empty:
        f.page_quality_class = "likely_scanned"
    elif f.low_text:
        f.page_quality_class = "low_text"
    elif f.noisy_text:
        f.page_quality_class = "digital_noisy"
    elif (
        f.alpha_ratio >= 0.4
        and 2.0 <= f.avg_token_length <= 15.0
        and f.entropy_proxy >= 0.15
    ):
        f.page_quality_class = "digital_clean"
    else:
        f.page_quality_class = "mixed_or_uncertain"

    return f


# ---------------------------------------------------------------------------
# Per-page text extraction from PDF (PyMuPDF)
# ---------------------------------------------------------------------------

def extract_pages_text(pdf_path: Path, max_pages: int | None = None) -> list[tuple[int, str]]:
    """
    Extract text from each page of a PDF independently.

    Args:
        pdf_path: Path to the PDF file.
        max_pages: If set, only extract the first N pages.

    Returns:
        List of (page_number_1based, page_text) tuples.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        logger.error("PyMuPDF (fitz) is required for page-level extraction")
        return []

    pages = []
    try:
        doc = fitz.open(str(pdf_path))
        total = len(doc)
        limit = total if max_pages is None else min(total, max_pages)
        for i in range(limit):
            page = doc[i]
            text = page.get_text()
            pages.append((i + 1, text))
        doc.close()
    except Exception as e:
        logger.error(f"Failed to extract pages from {pdf_path}: {e}")

    return pages


# ---------------------------------------------------------------------------
# Document-level quality summary
# ---------------------------------------------------------------------------

@dataclass
class DocumentQualitySummary:
    """Aggregated quality summary for an entire document."""

    document_id: str = ""
    source_path: str = ""
    total_pages: int = 0
    pages_analyzed: int = 0
    pages_with_text: int = 0

    # Class counts
    digital_clean_pages: int = 0
    digital_noisy_pages: int = 0
    low_text_pages: int = 0
    likely_scanned_pages: int = 0
    mixed_or_uncertain_pages: int = 0

    # Score stats
    mean_page_quality_score: float = 0.0
    median_page_quality_score: float = 0.0
    min_page_quality_score: float = 0.0
    max_page_quality_score: float = 0.0

    # Fractions
    low_text_fraction: float = 0.0
    likely_scanned_fraction: float = 0.0
    noisy_fraction: float = 0.0
    clean_fraction: float = 0.0

    # Document-level classification
    dominant_document_quality_class: str = ""


def summarize_document_quality(
    page_features: list[PageQualityFeatures],
    document_id: str = "",
    source_path: str = "",
    total_pages: int | None = None,
) -> DocumentQualitySummary:
    """
    Aggregate page-level quality features into a document-level summary.

    Document-level class rules (deterministic, calibrated against pilot set):
        - digital_clean requires ALL of:
            - clean_fraction >= 0.85
            - mean_page_quality_score >= 0.78
            - degraded_fraction (scanned+noisy+mixed) <= 0.10
        - If >= 40% pages are likely_scanned -> mostly_scanned
        - If mean score < 0.3 -> poor_extractability
        - If >= 30% pages are digital_noisy -> digital_noisy
        - Otherwise -> mixed_quality

    Args:
        page_features: List of classified PageQualityFeatures.
        document_id: Identifier for the document.
        source_path: File path for traceability.
        total_pages: Total pages in the PDF (may exceed len(page_features) if capped).

    Returns:
        DocumentQualitySummary with all aggregated fields.
    """
    s = DocumentQualitySummary(
        document_id=document_id,
        source_path=source_path,
    )

    n = len(page_features)
    if n == 0:
        s.dominant_document_quality_class = "poor_extractability"
        return s

    s.pages_analyzed = n
    s.total_pages = total_pages if total_pages is not None else n

    # Count classes
    class_counts = Counter(f.page_quality_class for f in page_features)
    s.digital_clean_pages = class_counts.get("digital_clean", 0)
    s.digital_noisy_pages = class_counts.get("digital_noisy", 0)
    s.low_text_pages = class_counts.get("low_text", 0)
    s.likely_scanned_pages = class_counts.get("likely_scanned", 0)
    s.mixed_or_uncertain_pages = class_counts.get("mixed_or_uncertain", 0)

    s.pages_with_text = sum(
        1 for f in page_features if f.extracted_char_count >= 30
    )

    # Scores
    scores = [f.page_quality_score for f in page_features]
    s.mean_page_quality_score = round(mean(scores), 4)
    s.median_page_quality_score = round(median(scores), 4)
    s.min_page_quality_score = round(min(scores), 4)
    s.max_page_quality_score = round(max(scores), 4)

    # Fractions
    s.low_text_fraction = round(s.low_text_pages / n, 4)
    s.likely_scanned_fraction = round(s.likely_scanned_pages / n, 4)
    s.noisy_fraction = round(s.digital_noisy_pages / n, 4)
    s.clean_fraction = round(s.digital_clean_pages / n, 4)

    # Degraded fraction: scanned + noisy + mixed_or_uncertain (excludes low_text
    # which often represents benign section dividers or TOC pages in born-digital docs)
    degraded_pages = (
        s.likely_scanned_pages + s.digital_noisy_pages + s.mixed_or_uncertain_pages
    )
    degraded_fraction = degraded_pages / n

    # Document-level class (strict cascade)
    #
    # digital_clean requires ALL of:
    #   1. clean_fraction >= 0.85 (at least 85% pages classified digital_clean)
    #   2. mean_page_quality_score >= 0.78 (average quality reflects clean extraction)
    #   3. degraded_fraction <= 0.10 (at most 10% scanned/noisy/mixed pages)
    #
    # This prevents scan-derived documents with readable OCR text from being
    # classified as digital_clean. Scan-origin docs typically have slightly
    # lower mean quality scores even when individual pages pass page-level
    # thresholds, because character/token distributions differ subtly from
    # truly born-digital text.
    if (
        s.clean_fraction >= 0.85
        and s.mean_page_quality_score >= 0.78
        and degraded_fraction <= 0.10
    ):
        s.dominant_document_quality_class = "digital_clean"
    elif s.likely_scanned_fraction >= 0.40:
        s.dominant_document_quality_class = "mostly_scanned"
    elif s.mean_page_quality_score < 0.30:
        s.dominant_document_quality_class = "poor_extractability"
    elif s.noisy_fraction >= 0.30:
        s.dominant_document_quality_class = "digital_noisy"
    else:
        s.dominant_document_quality_class = "mixed_quality"

    return s


# ---------------------------------------------------------------------------
# Batch analysis: analyze all PDFs in a directory
# ---------------------------------------------------------------------------

def analyze_pdf_quality(
    pdf_path: Path,
    max_pages: int | None = None,
) -> tuple[list[PageQualityFeatures], DocumentQualitySummary]:
    """
    Analyze a single PDF: extract pages, compute features, classify, summarize.

    Args:
        pdf_path: Path to PDF file.
        max_pages: Optional page cap.

    Returns:
        (page_features_list, document_summary)
    """
    from .pdf_utils import get_pdf_page_count

    total_pages = get_pdf_page_count(pdf_path)
    pages = extract_pages_text(pdf_path, max_pages=max_pages)

    page_features = []
    for page_num, page_text in pages:
        feats = analyze_page_text(
            page_text,
            page_number=page_num,
            source_pdf=pdf_path.name,
        )
        classify_page_quality(feats)
        page_features.append(feats)

    doc_summary = summarize_document_quality(
        page_features,
        document_id=pdf_path.stem,
        source_path=str(pdf_path),
        total_pages=total_pages,
    )

    return page_features, doc_summary


def analyze_corpus_quality(
    pdf_dir: Path,
    max_pages_per_pdf: int | None = None,
    pdf_limit: int | None = None,
) -> tuple[list[PageQualityFeatures], list[DocumentQualitySummary]]:
    """
    Analyze all PDFs in a directory.

    Args:
        pdf_dir: Directory containing PDF files.
        max_pages_per_pdf: Optional page cap per PDF.
        pdf_limit: Optional limit on number of PDFs to process.

    Returns:
        (all_page_features, all_document_summaries)
    """
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if pdf_limit is not None and pdf_limit > 0:
        pdf_files = pdf_files[:pdf_limit]

    all_pages: list[PageQualityFeatures] = []
    all_docs: list[DocumentQualitySummary] = []

    for pdf_path in pdf_files:
        logger.info(f"Analyzing quality: {pdf_path.name}")
        try:
            page_feats, doc_summary = analyze_pdf_quality(pdf_path, max_pages=max_pages_per_pdf)
            all_pages.extend(page_feats)
            all_docs.append(doc_summary)
        except Exception as e:
            logger.error(f"Failed to analyze {pdf_path.name}: {e}")
            # Still record a failed doc summary
            all_docs.append(DocumentQualitySummary(
                document_id=pdf_path.stem,
                source_path=str(pdf_path),
                dominant_document_quality_class="poor_extractability",
            ))

    return all_pages, all_docs


# ---------------------------------------------------------------------------
# Output persistence
# ---------------------------------------------------------------------------

def write_quality_outputs(
    page_features: list[PageQualityFeatures],
    doc_summaries: list[DocumentQualitySummary],
    output_dir: Path,
) -> dict[str, Path]:
    """
    Persist quality analysis results to structured files.

    Outputs:
        - page_quality.jsonl: one JSON object per page
        - document_quality.json: list of document summaries
        - document_quality.csv: tabular document summary

    Args:
        page_features: All page-level features.
        doc_summaries: All document-level summaries.
        output_dir: Directory to write outputs into.

    Returns:
        Dict mapping output name to file path.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}

    # Page-level JSONL
    page_path = output_dir / "page_quality.jsonl"
    with open(page_path, "w", encoding="utf-8") as fh:
        for pf in page_features:
            fh.write(json.dumps(asdict(pf), default=str) + "\n")
    paths["page_quality_jsonl"] = page_path
    logger.info(f"Wrote {len(page_features)} page records to {page_path}")

    # Document-level JSON
    doc_json_path = output_dir / "document_quality.json"
    with open(doc_json_path, "w", encoding="utf-8") as fh:
        json.dump(
            [asdict(ds) for ds in doc_summaries],
            fh,
            indent=2,
            default=str,
        )
    paths["document_quality_json"] = doc_json_path
    logger.info(f"Wrote {len(doc_summaries)} document records to {doc_json_path}")

    # Document-level CSV
    doc_csv_path = output_dir / "document_quality.csv"
    if doc_summaries:
        fieldnames = list(asdict(doc_summaries[0]).keys())
        with open(doc_csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for ds in doc_summaries:
                writer.writerow(asdict(ds))
    paths["document_quality_csv"] = doc_csv_path
    logger.info(f"Wrote document CSV to {doc_csv_path}")

    return paths


# ---------------------------------------------------------------------------
# Failure taxonomy helpers (extension points)
# ---------------------------------------------------------------------------

def is_ingestion_related_failure(
    source_pdf: str,
    doc_summaries: list[DocumentQualitySummary],
    threshold_score: float = 0.4,
) -> bool:
    """
    Check if a retrieval failure may be ingestion-related based on source doc quality.

    This is an extension point for future failure taxonomy.

    Args:
        source_pdf: Filename of the source PDF.
        doc_summaries: Document quality summaries from analyze_corpus_quality.
        threshold_score: Quality score below which a document is considered
            potentially responsible for ingestion-related failures.

    Returns:
        True if the source document has poor extractability.
    """
    for ds in doc_summaries:
        if Path(ds.source_path).name == source_pdf or ds.document_id == Path(source_pdf).stem:
            return (
                ds.mean_page_quality_score < threshold_score
                or ds.dominant_document_quality_class
                in ("poor_extractability", "mostly_scanned", "digital_noisy")
            )
    return False


def get_chunk_page_quality(
    source_pdf: str,
    page_number: int,
    page_features: list[PageQualityFeatures],
) -> PageQualityFeatures | None:
    """
    Look up page quality features for a specific chunk's source page.

    Extension point for per-chunk quality annotation.

    Args:
        source_pdf: PDF filename.
        page_number: 1-based page number.
        page_features: All page features from analysis.

    Returns:
        Matching PageQualityFeatures or None.
    """
    for pf in page_features:
        if pf.source_pdf == source_pdf and pf.page_number == page_number:
            return pf
    return None
