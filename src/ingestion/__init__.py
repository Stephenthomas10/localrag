"""Ingestion module for PDF processing and chunking."""

from .pipeline import ingest_pdf, ingest_batch
from .docling_ingest import docling_convert
from .marker_ingest import marker_convert
from .ocr_tesseract import tesseract_ocr
from .ocr_paddle import paddle_ocr
from .cleanup import cleanup_text
from .structure_chunker import chunk_document
from .confidence import compute_confidence

__all__ = [
    "ingest_pdf",
    "ingest_batch",
    "docling_convert",
    "marker_convert",
    "tesseract_ocr",
    "paddle_ocr",
    "cleanup_text",
    "chunk_document",
    "compute_confidence",
]
