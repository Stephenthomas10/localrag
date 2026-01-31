"""Docling-based PDF ingestion with structure preservation."""

from pathlib import Path
from typing import Any, Optional
from dataclasses import dataclass, field
import json
import os
from loguru import logger


@dataclass
class DoclingMeta:
    """Metadata from Docling conversion."""
    pages: int = 0
    tables_found: int = 0
    headings_found: int = 0
    figures_found: int = 0
    conversion_time: float = 0.0
    success: bool = False
    error: Optional[str] = None
    page_boundaries: list[int] = field(default_factory=list)
    ocr_used: bool = False


def check_docling_ocr_models_cached() -> bool:
    """
    Check if Docling OCR models are already cached locally.

    Returns:
        True if models appear to be cached, False otherwise
    """
    try:
        # Check common cache locations for OCR models
        cache_dirs = [
            os.path.expanduser("~/.cache/docling"),
            os.path.expanduser("~/.cache/huggingface"),
            os.path.expanduser("~/.EasyOCR"),
            os.path.expanduser("~/.rapidocr"),
        ]

        for cache_dir in cache_dirs:
            if os.path.exists(cache_dir):
                # Check if it has substantial content
                try:
                    total_size = sum(
                        f.stat().st_size
                        for f in Path(cache_dir).rglob("*")
                        if f.is_file()
                    )
                    if total_size > 10_000_000:  # > 10MB suggests models cached
                        return True
                except Exception:
                    pass

        return False
    except Exception:
        return False


def docling_convert(
    pdf_path: Path,
    output_dir: Optional[Path] = None,
    enable_ocr: bool = False,
) -> tuple[str, dict[str, Any], DoclingMeta]:
    """
    Convert PDF to structured Markdown and JSON using Docling.

    Docling preserves:
    - Reading order
    - Table structures
    - Headings hierarchy
    - Page boundaries

    Args:
        pdf_path: Path to PDF file
        output_dir: Optional directory to save outputs
        enable_ocr: Whether to enable Docling's built-in OCR (default False).
                   WARNING: Enabling OCR may trigger model downloads (~500MB+)
                   and significantly increase processing time.

    Returns:
        Tuple of (markdown_text, json_structure, metadata)

    Raises:
        ImportError: If docling is not installed
        RuntimeError: If conversion fails
    """
    import time
    start_time = time.perf_counter()
    meta = DoclingMeta()
    meta.ocr_used = enable_ocr

    # Warn about potential downloads if OCR enabled
    if enable_ocr and not check_docling_ocr_models_cached():
        logger.warning(
            "OCR enabled but models may not be cached. "
            "This could trigger downloads (~500MB). "
            "Set enable_ocr=False for offline operation."
        )

    try:
        from docling.document_converter import DocumentConverter
    except ImportError as e:
        meta.error = f"Docling not installed: {e}"
        meta.success = False
        logger.warning(f"Docling import failed: {e}")
        return "", {}, meta

    try:
        logger.info(f"Starting Docling conversion for: {pdf_path.name} (ocr={enable_ocr})")

        # Configure converter with OCR disabled by default
        # Docling 1.x+ uses pipeline options differently
        try:
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import PdfFormatOption

            pipeline_options = PdfPipelineOptions()
            pipeline_options.do_ocr = enable_ocr
            pipeline_options.do_table_structure = True

            # Create converter with explicit options
            converter = DocumentConverter(
                format_options={
                    "pdf": PdfFormatOption(pipeline_options=pipeline_options)
                }
            )
        except (ImportError, TypeError, AttributeError) as e:
            # Fallback for different Docling versions
            logger.debug(f"Using fallback Docling configuration: {e}")
            converter = DocumentConverter()

        # Convert the document
        result = converter.convert(str(pdf_path))

        # Extract document structure
        doc = result.document

        # Get markdown output
        md_text = doc.export_to_markdown()

        # Build JSON structure
        json_obj = {
            "source": str(pdf_path),
            "pages": [],
            "tables": [],
            "headings": [],
            "metadata": {
                "ocr_used": enable_ocr,
            }
        }

        # Extract page information
        if hasattr(doc, 'pages'):
            meta.pages = len(doc.pages)
            for i, page in enumerate(doc.pages):
                page_info = {
                    "page_num": i + 1,
                    "text_blocks": []
                }
                json_obj["pages"].append(page_info)
                meta.page_boundaries.append(len(md_text.split('\n')))

        # Extract tables
        if hasattr(doc, 'tables'):
            meta.tables_found = len(doc.tables)
            for table in doc.tables:
                table_info = {
                    "page": getattr(table, 'page_no', 0),
                    "content": str(table) if hasattr(table, '__str__') else ""
                }
                json_obj["tables"].append(table_info)

        # Extract headings from markdown
        headings = []
        for line in md_text.split('\n'):
            if line.startswith('#'):
                level = len(line) - len(line.lstrip('#'))
                text = line.lstrip('#').strip()
                headings.append({"level": level, "text": text})
        meta.headings_found = len(headings)
        json_obj["headings"] = headings

        # Save outputs if output_dir provided
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            md_path = output_dir / f"{pdf_path.stem}_docling.md"
            json_path = output_dir / f"{pdf_path.stem}_docling.json"

            md_path.write_text(md_text, encoding='utf-8')
            json_path.write_text(json.dumps(json_obj, indent=2, ensure_ascii=False), encoding='utf-8')
            logger.debug(f"Saved Docling outputs to {output_dir}")

        meta.conversion_time = time.perf_counter() - start_time
        meta.success = True
        logger.info(
            f"Docling conversion complete: {meta.pages} pages, "
            f"{meta.tables_found} tables, {meta.headings_found} headings, "
            f"{meta.conversion_time:.2f}s"
        )

        return md_text, json_obj, meta

    except Exception as e:
        error_msg = str(e)
        meta.error = error_msg
        meta.success = False
        meta.conversion_time = time.perf_counter() - start_time

        # Detect OCR model download attempts
        if any(kw in error_msg.lower() for kw in ['download', 'rapidocr', 'easyocr', 'model']):
            logger.warning(
                "Detected potential OCR model download attempt. "
                "For offline operation, set ingestion.docling.enable_ocr=false "
                "in your config file."
            )

        logger.error(f"Docling conversion failed: {e}")
        return "", {}, meta


# Global state for tracking rolling average
_docling_timing_stats = {
    "samples": [],
    "rolling_secs_per_page": 15.0,  # Initial estimate
}


def estimate_docling_time(
    pdf_path: Path,
    seconds_per_page: float = 15.0,
    cold_start_penalty: float = 120.0,
    use_rolling_average: bool = True,
) -> float:
    """
    Estimate Docling conversion time based on page count.

    Based on observed data:
    - 4 pages → 64.8s (~16.2 s/page)
    - 287 pages → 3746.4s (~13.1 s/page)

    Default estimate: 15 sec/page + cold start penalty for first run.

    Args:
        pdf_path: Path to PDF
        seconds_per_page: Base seconds per page (default 15.0)
        cold_start_penalty: Additional time for first run/model loading (default 120s)
        use_rolling_average: Use rolling average from previous runs if available

    Returns:
        Estimated time in seconds
    """
    global _docling_timing_stats

    # Use rolling average if available
    if use_rolling_average and _docling_timing_stats["samples"]:
        seconds_per_page = _docling_timing_stats["rolling_secs_per_page"]

    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(pdf_path))
        pages = len(doc)
        doc.close()
    except Exception:
        # Fallback: estimate from file size (1MB ~ 50 pages)
        size_mb = pdf_path.stat().st_size / (1024 * 1024)
        pages = max(1, int(size_mb * 50))

    # Determine if cold start penalty applies
    # Check if Docling models are likely cached
    penalty = 0.0
    if not _docling_timing_stats["samples"] and not check_docling_ocr_models_cached():
        penalty = cold_start_penalty

    return (pages * seconds_per_page) + penalty


def update_docling_timing_stats(pages: int, actual_seconds: float):
    """
    Update rolling average timing stats after a conversion.

    Args:
        pages: Number of pages processed
        actual_seconds: Actual processing time
    """
    global _docling_timing_stats

    if pages > 0:
        secs_per_page = actual_seconds / pages
        _docling_timing_stats["samples"].append({
            "pages": pages,
            "seconds": actual_seconds,
            "secs_per_page": secs_per_page,
        })

        # Keep last 10 samples
        _docling_timing_stats["samples"] = _docling_timing_stats["samples"][-10:]

        # Update rolling average
        total_pages = sum(s["pages"] for s in _docling_timing_stats["samples"])
        total_seconds = sum(s["seconds"] for s in _docling_timing_stats["samples"])
        if total_pages > 0:
            _docling_timing_stats["rolling_secs_per_page"] = total_seconds / total_pages

        logger.debug(
            f"Updated timing stats: {secs_per_page:.2f} s/page, "
            f"rolling avg: {_docling_timing_stats['rolling_secs_per_page']:.2f} s/page"
        )


def get_docling_timing_stats() -> dict:
    """Get current timing statistics."""
    return _docling_timing_stats.copy()
