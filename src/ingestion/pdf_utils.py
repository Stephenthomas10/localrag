"""PDF utility functions for page manipulation."""

import tempfile
from pathlib import Path
from typing import Optional, Tuple
from contextlib import contextmanager
from loguru import logger


def get_pdf_page_count(pdf_path: Path) -> int:
    """
    Get the number of pages in a PDF using PyMuPDF.

    Args:
        pdf_path: Path to PDF file

    Returns:
        Number of pages, or 0 if cannot be determined
    """
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(str(pdf_path))
        count = len(doc)
        doc.close()
        return count
    except Exception as e:
        logger.warning(f"Failed to get page count for {pdf_path}: {e}")
        return 0


def truncate_pdf_to_pages(
    pdf_path: Path,
    max_pages: int,
    output_path: Optional[Path] = None,
) -> Tuple[Path, int]:
    """
    Create a truncated PDF with only the first N pages.

    Args:
        pdf_path: Source PDF path
        max_pages: Maximum pages to keep
        output_path: Optional output path. If None, creates a temp file.

    Returns:
        Tuple of (output_path, actual_pages_kept)
    """
    import fitz  # PyMuPDF

    pdf_path = Path(pdf_path)
    doc = fitz.open(str(pdf_path))
    total_pages = len(doc)

    if total_pages <= max_pages:
        # No truncation needed
        doc.close()
        return pdf_path, total_pages

    # Create output path if not specified
    if output_path is None:
        suffix = f"_truncated_{max_pages}p.pdf"
        output_path = Path(tempfile.gettempdir()) / (pdf_path.stem + suffix)

    # Create new document with first N pages
    new_doc = fitz.open()
    new_doc.insert_pdf(doc, from_page=0, to_page=max_pages - 1)

    new_doc.save(str(output_path))
    new_doc.close()
    doc.close()

    logger.debug(f"Truncated PDF: {total_pages} -> {max_pages} pages: {output_path}")
    return output_path, max_pages


@contextmanager
def truncated_pdf_context(pdf_path: Path, max_pages: int):
    """
    Context manager that provides a truncated PDF if needed.

    Automatically cleans up temporary files.

    Args:
        pdf_path: Source PDF path
        max_pages: Maximum pages to process

    Yields:
        Tuple of (pdf_path_to_use, actual_pages, was_truncated)
    """
    pdf_path = Path(pdf_path)
    total_pages = get_pdf_page_count(pdf_path)

    if total_pages <= max_pages:
        # No truncation needed
        yield pdf_path, total_pages, False
        return

    # Create truncated version
    truncated_path, pages_kept = truncate_pdf_to_pages(pdf_path, max_pages)
    was_truncated = truncated_path != pdf_path

    try:
        yield truncated_path, pages_kept, was_truncated
    finally:
        # Clean up temp file if we created one
        if was_truncated and truncated_path.exists():
            try:
                truncated_path.unlink()
                logger.debug(f"Cleaned up truncated PDF: {truncated_path}")
            except Exception as e:
                logger.warning(f"Failed to clean up {truncated_path}: {e}")


def extract_text_pymupdf(
    pdf_path: Path,
    max_pages: Optional[int] = None,
) -> Tuple[str, int]:
    """
    Extract text from PDF using PyMuPDF.

    Args:
        pdf_path: Path to PDF
        max_pages: Maximum pages to extract (None = all)

    Returns:
        Tuple of (extracted_text, pages_processed)
    """
    import fitz  # PyMuPDF

    doc = fitz.open(str(pdf_path))
    total_pages = len(doc)
    pages_to_process = total_pages if max_pages is None else min(total_pages, max_pages)

    text_parts = []
    for i in range(pages_to_process):
        page = doc[i]
        text = page.get_text()
        if text.strip():
            text_parts.append(f"<!-- Page {i+1} -->\n{text}")

    doc.close()

    full_text = "\n\n".join(text_parts)
    return full_text, pages_to_process
