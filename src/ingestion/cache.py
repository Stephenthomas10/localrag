"""PDF content hashing and cache management for ingestion pipeline."""

import hashlib
import json
import os
from pathlib import Path
from typing import Optional
from datetime import datetime
from dataclasses import dataclass, asdict
from loguru import logger


def file_sha256(path: str, chunk_size: int = 1024 * 1024) -> str:
    """
    Compute SHA256 hash of a file.

    Args:
        path: Path to file
        chunk_size: Read chunk size (default 1MB)

    Returns:
        Hexadecimal SHA256 hash string
    """
    sha256 = hashlib.sha256()
    path = Path(path)

    with open(path, 'rb') as f:
        while True:
            data = f.read(chunk_size)
            if not data:
                break
            sha256.update(data)

    return sha256.hexdigest()


@dataclass
class RunMeta:
    """Metadata for a cached ingestion run."""
    pdf_filename: str
    pdf_path: str
    pdf_sha256: str
    created_at: str
    engine: str
    config: dict
    page_count: int
    pages_processed: int
    run_id: str = ""
    success: bool = True
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RunMeta":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


def get_cached_run_for_pdf(
    pdf_path: str,
    runs_dir: str,
    required_pages: Optional[int] = None,
) -> Optional[str]:
    """
    Find a cached run for a PDF based on content hash.

    Args:
        pdf_path: Path to the PDF file
        runs_dir: Directory containing run folders
        required_pages: If set, only return cache if pages_processed >= this value

    Returns:
        Path to the cached run folder if found, None otherwise
    """
    pdf_path = Path(pdf_path)
    runs_dir = Path(runs_dir)

    if not pdf_path.exists():
        logger.warning(f"PDF not found: {pdf_path}")
        return None

    if not runs_dir.exists():
        return None

    # Compute hash of the PDF
    try:
        pdf_hash = file_sha256(str(pdf_path))
    except Exception as e:
        logger.warning(f"Failed to hash PDF {pdf_path}: {e}")
        return None

    # Search through all run folders for a matching hash
    for run_folder in runs_dir.iterdir():
        if not run_folder.is_dir():
            continue

        # Look for run_meta.json in run folder or its subdirectories
        meta_candidates = [
            run_folder / "run_meta.json",
        ]

        # Also check PDF-named subdirectories
        pdf_stem = pdf_path.stem
        pdf_subdir = run_folder / pdf_stem
        if pdf_subdir.exists():
            meta_candidates.append(pdf_subdir / "run_meta.json")

        for meta_path in meta_candidates:
            if not meta_path.exists():
                continue

            try:
                with open(meta_path, 'r', encoding='utf-8') as f:
                    meta_data = json.load(f)

                # Check hash match
                if meta_data.get("pdf_sha256") == pdf_hash:
                    # Check pages processed if required
                    if required_pages is not None:
                        pages_done = meta_data.get("pages_processed", 0)
                        if pages_done < required_pages:
                            logger.debug(
                                f"Cache found but insufficient pages: "
                                f"{pages_done} < {required_pages}"
                            )
                            continue

                    # Return the folder containing run_meta.json
                    cached_folder = str(meta_path.parent)
                    logger.info(f"Cache hit: {pdf_path.name} -> {cached_folder}")
                    return cached_folder

            except Exception as e:
                logger.debug(f"Failed to read {meta_path}: {e}")
                continue

    logger.debug(f"Cache miss: {pdf_path.name}")
    return None


def save_run_meta(
    run_folder: Path,
    pdf_path: Path,
    pdf_sha256: str,
    engine: str,
    config: dict,
    page_count: int,
    pages_processed: int,
    run_id: str = "",
    success: bool = True,
    error: Optional[str] = None,
) -> Path:
    """
    Save run metadata to run_meta.json.

    Args:
        run_folder: Directory to save metadata in
        pdf_path: Original PDF path
        pdf_sha256: Hash of the PDF
        engine: Conversion engine used
        config: Configuration subset
        page_count: Total pages in PDF
        pages_processed: Pages actually processed
        run_id: Run identifier
        success: Whether run succeeded
        error: Error message if failed

    Returns:
        Path to the saved run_meta.json
    """
    run_folder = Path(run_folder)
    run_folder.mkdir(parents=True, exist_ok=True)

    meta = RunMeta(
        pdf_filename=pdf_path.name,
        pdf_path=str(pdf_path.absolute()),
        pdf_sha256=pdf_sha256,
        created_at=datetime.now().isoformat(),
        engine=engine,
        config=config,
        page_count=page_count,
        pages_processed=pages_processed,
        run_id=run_id,
        success=success,
        error=error,
    )

    meta_path = run_folder / "run_meta.json"
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta.to_dict(), f, indent=2)

    logger.debug(f"Saved run metadata: {meta_path}")
    return meta_path


def load_run_meta(run_folder: Path) -> Optional[RunMeta]:
    """Load run metadata from a run folder."""
    meta_path = Path(run_folder) / "run_meta.json"

    if not meta_path.exists():
        return None

    try:
        with open(meta_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return RunMeta.from_dict(data)
    except Exception as e:
        logger.warning(f"Failed to load run metadata: {e}")
        return None


def load_cached_chunks(run_folder: Path) -> list[dict]:
    """
    Load chunks from a cached run folder.

    Looks for *_chunks.jsonl files in the run folder.

    Returns:
        List of chunk dictionaries
    """
    run_folder = Path(run_folder)
    chunks = []

    # Find chunk files
    chunk_files = list(run_folder.glob("*_chunks.jsonl"))

    for chunk_file in chunk_files:
        try:
            with open(chunk_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        chunks.append(json.loads(line))
        except Exception as e:
            logger.warning(f"Failed to load chunks from {chunk_file}: {e}")

    logger.debug(f"Loaded {len(chunks)} chunks from cache: {run_folder}")
    return chunks


def clear_cache(runs_dir: str, older_than_days: Optional[int] = None):
    """
    Clear cached runs.

    Args:
        runs_dir: Directory containing run folders
        older_than_days: If set, only clear runs older than this many days
    """
    runs_dir = Path(runs_dir)

    if not runs_dir.exists():
        return

    import shutil
    from datetime import timedelta

    cutoff = None
    if older_than_days is not None:
        cutoff = datetime.now() - timedelta(days=older_than_days)

    cleared = 0
    for run_folder in runs_dir.iterdir():
        if not run_folder.is_dir():
            continue

        if cutoff is not None:
            meta = load_run_meta(run_folder)
            if meta:
                try:
                    created = datetime.fromisoformat(meta.created_at)
                    if created > cutoff:
                        continue
                except Exception:
                    pass

        try:
            shutil.rmtree(run_folder)
            cleared += 1
        except Exception as e:
            logger.warning(f"Failed to remove {run_folder}: {e}")

    logger.info(f"Cleared {cleared} cached runs from {runs_dir}")
