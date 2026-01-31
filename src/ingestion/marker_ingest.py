"""Marker-based PDF ingestion with layout preservation."""

from pathlib import Path
from typing import Any, Optional
from dataclasses import dataclass, field
import json
from loguru import logger


@dataclass
class MarkerMeta:
    """Metadata from Marker conversion."""
    pages: int = 0
    tables_found: int = 0
    headings_found: int = 0
    images_found: int = 0
    equations_found: int = 0
    conversion_time: float = 0.0
    success: bool = False
    error: Optional[str] = None
    page_boundaries: list[int] = field(default_factory=list)


def marker_convert(
    pdf_path: Path,
    output_dir: Optional[Path] = None,
    max_pages: Optional[int] = None,
) -> tuple[str, dict[str, Any], MarkerMeta]:
    """
    Convert PDF to Markdown using Marker.

    Marker excels at:
    - Math-heavy documents (LaTeX equations)
    - Complex layouts
    - Scientific papers

    Args:
        pdf_path: Path to PDF file
        output_dir: Optional directory to save outputs
        max_pages: Optional limit on pages to process

    Returns:
        Tuple of (markdown_text, json_structure, metadata)

    Raises:
        ImportError: If marker is not installed
        RuntimeError: If conversion fails
    """
    import time
    start_time = time.perf_counter()
    meta = MarkerMeta()

    try:
        from marker.convert import convert_single_pdf
        from marker.models import load_all_models
    except ImportError as e:
        meta.error = f"Marker not installed: {e}"
        meta.success = False
        logger.warning(f"Marker import failed: {e}")
        return "", {}, meta

    try:
        logger.info(f"Starting Marker conversion for: {pdf_path.name}")

        # Load models (cached after first load)
        model_lst = load_all_models()

        # Convert PDF
        full_text, images, out_meta = convert_single_pdf(
            str(pdf_path),
            model_lst,
            max_pages=max_pages,
            langs=["English"],
            batch_multiplier=1,  # Conservative for CPU
        )

        md_text = full_text

        # Build JSON structure
        json_obj = {
            "source": str(pdf_path),
            "pages": [],
            "tables": [],
            "headings": [],
            "equations": [],
            "metadata": out_meta if isinstance(out_meta, dict) else {}
        }

        # Extract page count from metadata or text markers
        if isinstance(out_meta, dict):
            meta.pages = out_meta.get('pages', 0)

        # Count images
        meta.images_found = len(images) if images else 0

        # Extract headings from markdown
        headings = []
        for line in md_text.split('\n'):
            stripped = line.strip()
            if stripped.startswith('#'):
                level = len(stripped) - len(stripped.lstrip('#'))
                text = stripped.lstrip('#').strip()
                if text:
                    headings.append({"level": level, "text": text})
        meta.headings_found = len(headings)
        json_obj["headings"] = headings

        # Detect tables (markdown table pattern)
        table_count = 0
        in_table = False
        for line in md_text.split('\n'):
            if '|' in line and not in_table:
                in_table = True
                table_count += 1
            elif '|' not in line and in_table:
                in_table = False
        meta.tables_found = table_count

        # Detect equations (LaTeX patterns)
        import re
        equations = re.findall(r'\$\$[\s\S]*?\$\$|\$[^$]+\$', md_text)
        meta.equations_found = len(equations)
        json_obj["equations"] = equations[:100]  # Limit stored equations

        # Save outputs if output_dir provided
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            md_path = output_dir / f"{pdf_path.stem}_marker.md"
            json_path = output_dir / f"{pdf_path.stem}_marker.json"

            md_path.write_text(md_text, encoding='utf-8')
            json_path.write_text(json.dumps(json_obj, indent=2, ensure_ascii=False), encoding='utf-8')
            logger.debug(f"Saved Marker outputs to {output_dir}")

        meta.conversion_time = time.perf_counter() - start_time
        meta.success = True
        logger.info(
            f"Marker conversion complete: {meta.pages} pages, "
            f"{meta.tables_found} tables, {meta.equations_found} equations, "
            f"{meta.conversion_time:.2f}s"
        )

        return md_text, json_obj, meta

    except Exception as e:
        meta.error = str(e)
        meta.success = False
        meta.conversion_time = time.perf_counter() - start_time
        logger.error(f"Marker conversion failed: {e}")
        return "", {}, meta


def marker_convert_simple(
    pdf_path: Path,
    output_dir: Optional[Path] = None,
) -> tuple[str, dict[str, Any], MarkerMeta]:
    """
    Simplified Marker conversion using PyMuPDF as fallback.

    Used when full Marker is not available but basic text extraction is needed.
    """
    import time
    start_time = time.perf_counter()
    meta = MarkerMeta()

    try:
        import fitz  # PyMuPDF
        logger.info(f"Using PyMuPDF fallback for: {pdf_path.name}")

        doc = fitz.open(str(pdf_path))
        meta.pages = len(doc)

        md_lines = []
        for page_num, page in enumerate(doc):
            text = page.get_text("text")
            md_lines.append(f"\n\n---\n*Page {page_num + 1}*\n\n")
            md_lines.append(text)

        doc.close()

        md_text = "".join(md_lines)

        # Build JSON structure
        json_obj = {
            "source": str(pdf_path),
            "pages": [{"page_num": i + 1} for i in range(meta.pages)],
            "tables": [],
            "headings": [],
            "metadata": {"fallback": "pymupdf"}
        }

        # Extract headings (simple heuristic: short capitalized lines)
        headings = []
        for line in md_text.split('\n'):
            stripped = line.strip()
            if (len(stripped) < 100 and
                stripped.isupper() and
                len(stripped) > 3):
                headings.append({"level": 1, "text": stripped.title()})
            elif stripped.startswith('#'):
                level = len(stripped) - len(stripped.lstrip('#'))
                text = stripped.lstrip('#').strip()
                if text:
                    headings.append({"level": level, "text": text})
        meta.headings_found = len(headings)
        json_obj["headings"] = headings

        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            md_path = output_dir / f"{pdf_path.stem}_pymupdf.md"
            json_path = output_dir / f"{pdf_path.stem}_pymupdf.json"
            md_path.write_text(md_text, encoding='utf-8')
            json_path.write_text(json.dumps(json_obj, indent=2, ensure_ascii=False), encoding='utf-8')

        meta.conversion_time = time.perf_counter() - start_time
        meta.success = True
        logger.info(f"PyMuPDF fallback complete: {meta.pages} pages, {meta.conversion_time:.2f}s")

        return md_text, json_obj, meta

    except Exception as e:
        meta.error = str(e)
        meta.success = False
        meta.conversion_time = time.perf_counter() - start_time
        logger.error(f"PyMuPDF fallback failed: {e}")
        return "", {}, meta


def estimate_marker_time(pdf_path: Path, seconds_per_page: float = 1.0) -> float:
    """
    Estimate Marker conversion time based on page count.

    Args:
        pdf_path: Path to PDF
        seconds_per_page: Estimated seconds per page (default 1.0)

    Returns:
        Estimated time in seconds
    """
    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        pages = len(doc)
        doc.close()
        return pages * seconds_per_page
    except Exception:
        size_mb = pdf_path.stat().st_size / (1024 * 1024)
        est_pages = max(1, int(size_mb * 50))
        return est_pages * seconds_per_page
