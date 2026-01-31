"""PaddleOCR for scanned PDFs (optional alternative to Tesseract)."""

from pathlib import Path
from typing import Any, Optional
from dataclasses import dataclass, field
import json
import tempfile
from loguru import logger


@dataclass
class PaddleMeta:
    """Metadata from PaddleOCR."""
    pages: int = 0
    total_chars: int = 0
    confidence_avg: float = 0.0
    dpi_used: int = 220
    language: str = "en"
    ocr_time: float = 0.0
    success: bool = False
    error: Optional[str] = None
    per_page_times: list[float] = field(default_factory=list)


def paddle_ocr(
    pdf_path: Path,
    output_dir: Optional[Path] = None,
    dpi: int = 220,
    language: str = "en",
    use_gpu: bool = False,
) -> tuple[str, dict[str, Any], PaddleMeta]:
    """
    OCR a PDF using PaddleOCR.

    PaddleOCR advantages:
    - Generally faster than Tesseract on CPU
    - Better for certain languages (Chinese, etc.)
    - Good table detection

    Args:
        pdf_path: Path to PDF file
        output_dir: Optional directory to save outputs
        dpi: Resolution for PDF-to-image conversion
        language: PaddleOCR language code ("en", "ch", etc.)
        use_gpu: Whether to use GPU (default False for CPU-only)

    Returns:
        Tuple of (markdown_text, json_structure, metadata)

    Raises:
        ImportError: If PaddleOCR not installed
        RuntimeError: If OCR fails
    """
    import time
    start_time = time.perf_counter()
    meta = PaddleMeta(dpi_used=dpi, language=language)

    try:
        from paddleocr import PaddleOCR
        from pdf2image import convert_from_path
    except ImportError as e:
        meta.error = f"PaddleOCR dependencies not installed: {e}"
        meta.success = False
        logger.warning(f"PaddleOCR import failed: {e}")
        return "", {}, meta

    try:
        logger.info(f"Starting PaddleOCR for: {pdf_path.name} at {dpi} DPI")

        # Estimate time
        est_time = estimate_paddle_time(pdf_path, dpi)
        logger.info(f"Estimated OCR time: {est_time:.1f}s")

        # Initialize PaddleOCR
        ocr = PaddleOCR(
            use_angle_cls=True,
            lang=language,
            use_gpu=use_gpu,
            show_log=False,
        )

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
                    # Convert PIL Image to numpy array
                    import numpy as np
                    img_array = np.array(image)

                    # Run OCR
                    result = ocr.ocr(img_array, cls=True)

                    # Extract text and confidence
                    page_lines = []
                    page_confs = []

                    if result and result[0]:
                        for line in result[0]:
                            text = line[1][0]
                            conf = line[1][1]
                            page_lines.append(text)
                            page_confs.append(conf)

                    page_text = '\n'.join(page_lines)
                    page_texts.append(f"\n\n---\n*Page {i + 1}*\n\n{page_text}")

                    if page_confs:
                        confidences.extend(page_confs)

                except Exception as e:
                    logger.warning(f"OCR failed for page {i + 1}: {e}")
                    page_texts.append(f"\n\n---\n*Page {i + 1}*\n\n[OCR FAILED: {e}]")

                page_time = time.perf_counter() - page_start
                meta.per_page_times.append(page_time)

        # Combine all pages
        md_text = "".join(page_texts)
        meta.total_chars = len(md_text)
        meta.confidence_avg = (sum(confidences) / len(confidences) * 100) if confidences else 0.0

        # Build JSON structure
        json_obj = {
            "source": str(pdf_path),
            "ocr_engine": "paddleocr",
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

        # Extract headings
        headings = []
        for line in md_text.split('\n'):
            stripped = line.strip()
            if len(stripped) < 80 and len(stripped) > 3 and stripped.isupper():
                headings.append({"level": 1, "text": stripped.title()})
        json_obj["headings"] = headings

        # Save outputs
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            md_path = output_dir / f"{pdf_path.stem}_paddle.md"
            json_path = output_dir / f"{pdf_path.stem}_paddle.json"

            md_path.write_text(md_text, encoding='utf-8')
            json_path.write_text(json.dumps(json_obj, indent=2, ensure_ascii=False), encoding='utf-8')

        meta.ocr_time = time.perf_counter() - start_time
        meta.success = True
        logger.info(
            f"PaddleOCR complete: {meta.pages} pages, "
            f"{meta.total_chars} chars, confidence {meta.confidence_avg:.1f}%, "
            f"{meta.ocr_time:.2f}s"
        )

        return md_text, json_obj, meta

    except Exception as e:
        meta.error = str(e)
        meta.success = False
        meta.ocr_time = time.perf_counter() - start_time
        logger.error(f"PaddleOCR failed: {e}")
        return "", {}, meta


def estimate_paddle_time(
    pdf_path: Path,
    dpi: int = 220,
    seconds_per_page_base: float = 2.0,
) -> float:
    """
    Estimate PaddleOCR time based on page count and DPI.

    PaddleOCR is generally faster than Tesseract on CPU.

    Args:
        pdf_path: Path to PDF
        dpi: DPI setting
        seconds_per_page_base: Base seconds per page

    Returns:
        Estimated time in seconds
    """
    dpi_factor = (dpi / 150) ** 1.3  # PaddleOCR scales better with DPI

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


def check_paddle_installed() -> tuple[bool, str]:
    """
    Check if PaddleOCR is installed.

    Returns:
        Tuple of (is_installed, version_or_error)
    """
    try:
        import paddleocr
        version = getattr(paddleocr, '__version__', 'unknown')
        return True, version
    except Exception as e:
        return False, str(e)
