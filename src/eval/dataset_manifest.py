"""Dataset manifest management for evaluation."""

import json
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field
from pydantic import BaseModel
from loguru import logger


class PDFInfo(BaseModel):
    """Information about a PDF in the dataset."""
    filename: str
    pages: int = 0
    file_size_bytes: int = 0
    has_ocr: bool = False
    category: str = "general"  # born-digital, scanned, mixed
    processed: bool = False
    chunk_count: int = 0


class DatasetManifest(BaseModel):
    """Manifest describing the evaluation dataset."""
    name: str = "localrag_eval"
    version: str = "1.0"
    description: str = ""
    pdfs: list[PDFInfo] = []
    total_questions: int = 0
    categories: dict[str, int] = {}

    @property
    def total_pdfs(self) -> int:
        return len(self.pdfs)

    @property
    def total_pages(self) -> int:
        return sum(p.pages for p in self.pdfs)


def load_manifest(path: Path) -> DatasetManifest:
    """Load dataset manifest from JSON file."""
    path = Path(path)
    if not path.exists():
        logger.warning(f"Manifest not found: {path}")
        return DatasetManifest()

    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    return DatasetManifest(**data)


def save_manifest(manifest: DatasetManifest, path: Path):
    """Save dataset manifest to JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(manifest.model_dump(), f, indent=2)

    logger.debug(f"Saved manifest to {path}")


def build_manifest_from_pdfs(
    pdf_dir: Path,
    questions_path: Optional[Path] = None,
) -> DatasetManifest:
    """
    Build a manifest by scanning PDFs directory.

    Args:
        pdf_dir: Directory containing PDFs
        questions_path: Optional path to questions file

    Returns:
        DatasetManifest
    """
    pdf_dir = Path(pdf_dir)
    manifest = DatasetManifest()

    # Scan PDFs
    pdf_files = list(pdf_dir.glob("*.pdf"))
    logger.info(f"Found {len(pdf_files)} PDFs in {pdf_dir}")

    for pdf_path in pdf_files:
        info = PDFInfo(filename=pdf_path.name)
        info.file_size_bytes = pdf_path.stat().st_size

        # Try to get page count
        try:
            import fitz
            doc = fitz.open(str(pdf_path))
            info.pages = len(doc)
            doc.close()
        except Exception:
            pass

        # Categorize (heuristic based on size)
        if info.file_size_bytes < 100_000 and info.pages > 5:
            info.category = "scanned"
        else:
            info.category = "born-digital"

        manifest.pdfs.append(info)

    # Count questions if available
    if questions_path and questions_path.exists():
        try:
            with open(questions_path, 'r', encoding='utf-8') as f:
                manifest.total_questions = sum(1 for _ in f)
        except Exception:
            pass

    # Build category counts
    manifest.categories = {}
    for pdf in manifest.pdfs:
        cat = pdf.category
        manifest.categories[cat] = manifest.categories.get(cat, 0) + 1

    return manifest


def validate_dataset(
    pdf_dir: Path,
    questions_path: Path,
    chunks_dir: Optional[Path] = None,
) -> tuple[bool, list[str]]:
    """
    Validate dataset for evaluation.

    Returns:
        Tuple of (is_valid, list of issues)
    """
    issues = []
    pdf_dir = Path(pdf_dir)
    questions_path = Path(questions_path)

    # Check PDFs
    pdf_files = list(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        issues.append(f"No PDFs found in {pdf_dir}")

    # Check questions
    if not questions_path.exists():
        issues.append(f"Questions file not found: {questions_path}")
    else:
        try:
            with open(questions_path, 'r', encoding='utf-8') as f:
                questions = [json.loads(line) for line in f if line.strip()]

            if not questions:
                issues.append("Questions file is empty")
            else:
                # Validate question format
                for i, q in enumerate(questions):
                    if 'question' not in q:
                        issues.append(f"Question {i} missing 'question' field")
                    if 'pdf_set' not in q and 'pdf' not in q:
                        issues.append(f"Question {i} missing PDF reference")

        except Exception as e:
            issues.append(f"Failed to parse questions: {e}")

    # Check chunks if specified
    if chunks_dir:
        chunks_dir = Path(chunks_dir)
        if not chunks_dir.exists():
            issues.append(f"Chunks directory not found: {chunks_dir}")
        else:
            chunk_files = list(chunks_dir.glob("**/*_chunks.jsonl"))
            if not chunk_files:
                issues.append("No chunk files found")

    is_valid = len(issues) == 0
    return is_valid, issues
