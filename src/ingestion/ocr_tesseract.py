"""Tesseract OCR for scanned PDFs."""

from pathlib import Path
from typing import Any, Optional
from dataclasses import dataclass, field
import json
import tempfile
from loguru import logger


@dataclass
class TesseractMeta:
    """Metadata from Tesseract OCR."""
    pages: int = 0
    total_chars: int = 0
    confidence_avg: float = 0.0
    dpi_used: int = 220
    language: str = "eng"
    ocr_time: float = 0.0
    success: bool = False
    error: Optional[str] = None
    per_page_times: list[float] = field(default_factory=list)


def tesseract_ocr(
    pdf_path: Path,
    output_dir: Optional[Path] = None,
    dpi: int = 220,
    language: str = "eng",
    timeout_per_page: int = 30,
) -> tuple[str, dict[str, Any], TesseractMeta]:
    """
    OCR a PDF using Tesseract.

    Converts PDF pages to images, then runs Tesseract on each.

    Args:
        pdf_path: Path to PDF file
        output_dir: Optional directory to save outputs
        dpi: Resolution for PDF-to-image conversion (default 220)
        language: Tesseract language code (default "eng")
        timeout_per_page: Max seconds per page (default 30)

    Returns:
        Tuple of (markdown_text, json_structure, metadata)

    Raises:
        ImportError: If dependencies not installed
        RuntimeError: If OCR fails
    """
    import time
    start_time = time.perf_counter()
    meta = TesseractMeta(dpi_used=dpi, language=language)

    try:
        import pytesseract
        from pdf2image import convert_from_path
    except ImportError as e:
        meta.error = f"OCR dependencies not installed: {e}"
        meta.success = False
        logger.warning(f"Tesseract OCR import failed: {e}")
        return "", {}, meta

    try:
        logger.info(f"Starting Tesseract OCR for: {pdf_path.name} at {dpi} DPI")

        # Estimate time before starting
        est_time = estimate_tesseract_time(pdf_path, dpi)
        logger.info(f"Estimated OCR time: {est_time:.1f}s")

        # Convert PDF to images
        with tempfile.TemporaryDirectory() as tmp_dir:
            logger.debug(f"Converting PDF to images at {dpi} DPI...")
            images = convert_from_path(
                str(pdf_path),
                dpi=dpi,
                output_folder=tmp_dir,
                fmt="png",
                thread_count=2,
            )
            meta.pages = len(images)
            logger.debug(f"Converted {meta.pages} pages to images")

            # OCR each page
            page_texts = []
            confidences = []

            for i, image in enumerate(images):
                page_start = time.perf_counter()
                logger.debug(f"OCR page {i + 1}/{meta.pages}...")

                try:
                    # Get detailed OCR data
                    ocr_data = pytesseract.image_to_data(
                        image,
                        lang=language,
                        output_type=pytesseract.Output.DICT,
                        timeout=timeout_per_page,
                    )

                    # Get plain text
                    text = pytesseract.image_to_string(
                        image,
                        lang=language,
                        timeout=timeout_per_page,
                    )

                    page_texts.append(f"\n\n---\n*Page {i + 1}*\n\n{text}")

                    # Calculate page confidence
                    page_confs = [
                        int(c) for c in ocr_data['conf']
                        if str(c).isdigit() and int(c) >= 0
                    ]
                    if page_confs:
                        confidences.append(sum(page_confs) / len(page_confs))

                except Exception as e:
                    logger.warning(f"OCR failed for page {i + 1}: {e}")
                    page_texts.append(f"\n\n---\n*Page {i + 1}*\n\n[OCR FAILED: {e}]")

                page_time = time.perf_counter() - page_start
                meta.per_page_times.append(page_time)

        # Combine all pages
        md_text = "".join(page_texts)
        meta.total_chars = len(md_text)
        meta.confidence_avg = sum(confidences) / len(confidences) if confidences else 0.0

        # Build JSON structure
        json_obj = {
            "source": str(pdf_path),
            "ocr_engine": "tesseract",
            "pages": [
                {
                    "page_num": i + 1,
                    "text": page_texts[i] if i < len(page_texts) else "",
                    "ocr_time": meta.per_page_times[i] if i < len(meta.per_page_times) else 0,
                }
                for i in range(meta.pages)
            ],
            "tables": [],
            "headings": [],
            "metadata": {
                "dpi": dpi,
                "language": language,
                "avg_confidence": meta.confidence_avg,
            }
        }

        # Extract headings (simple heuristic)
        headings = []
        for line in md_text.split('\n'):
            stripped = line.strip()
            if (len(stripped) < 80 and
                len(stripped) > 3 and
                stripped.isupper()):
                headings.append({"level": 1, "text": stripped.title()})
        json_obj["headings"] = headings

        # Save outputs
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            md_path = output_dir / f"{pdf_path.stem}_tesseract.md"
            json_path = output_dir / f"{pdf_path.stem}_tesseract.json"

            md_path.write_text(md_text, encoding='utf-8')
            json_path.write_text(json.dumps(json_obj, indent=2, ensure_ascii=False), encoding='utf-8')
            logger.debug(f"Saved Tesseract outputs to {output_dir}")

        meta.ocr_time = time.perf_counter() - start_time
        meta.success = True
        logger.info(
            f"Tesseract OCR complete: {meta.pages} pages, "
            f"{meta.total_chars} chars, confidence {meta.confidence_avg:.1f}%, "
            f"{meta.ocr_time:.2f}s"
        )

        return md_text, json_obj, meta

    except Exception as e:
        meta.error = str(e)
        meta.success = False
        meta.ocr_time = time.perf_counter() - start_time
        logger.error(f"Tesseract OCR failed: {e}")
        return "", {}, meta


def estimate_tesseract_time(
    pdf_path: Path,
    dpi: int = 220,
    seconds_per_page_base: float = 3.0,
) -> float:
    """
    Estimate Tesseract OCR time based on page count and DPI.

    Args:
        pdf_path: Path to PDF
        dpi: DPI setting (higher = slower)
        seconds_per_page_base: Base seconds per page at 150 DPI

    Returns:
        Estimated time in seconds
    """
    # DPI scaling factor: 220 DPI is ~1.5x slower than 150 DPI
    dpi_factor = (dpi / 150) ** 1.5

    try:
        import fitz
        doc = fitz.open(str(pdf_path))
        pages = len(doc)
        doc.close()
        return pages * seconds_per_page_base * dpi_factor
    except Exception:
        size_mb = pdf_path.stat().st_size / (1024 * 1024)
        est_pages = max(1, int(size_mb * 50))
        return est_pages * seconds_per_page_base * dpi_factor


def check_tesseract_installed() -> tuple[bool, str]:
    """
    Check if Tesseract is installed and accessible.

    Returns:
        Tuple of (is_installed, version_or_error)
    """
    try:
        import pytesseract
        version = pytesseract.get_tesseract_version()
        return True, str(version)
    except Exception as e:
        return False, str(e)
