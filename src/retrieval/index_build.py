"""Index building utilities for retrieval."""

import hashlib
import json
import time
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
from loguru import logger
from rich.console import Console
from rich.table import Table

from .bm25_index import BM25Index, BM25Config, estimate_bm25_build_time
from .faiss_index import FAISSIndex, FAISSConfig, estimate_faiss_build_time


def compute_index_fingerprint(
    chunks: list[dict],
    config: "IndexConfig",
) -> str:
    """
    Compute a fingerprint for caching indices.

    Fingerprint is based on:
    - Sorted chunk_ids
    - Embedding model
    - Index type
    - Normalization setting
    """
    # Hash sorted chunk_ids
    chunk_ids = sorted([c.get('chunk_id', '') for c in chunks])
    chunk_ids_str = '\n'.join(chunk_ids)
    chunk_hash = hashlib.sha256(chunk_ids_str.encode()).hexdigest()[:16]

    # Include config settings
    config_str = f"{config.embedding_model}|{config.faiss_index_type}|{config.normalize_embeddings}"
    config_hash = hashlib.sha256(config_str.encode()).hexdigest()[:8]

    return f"{chunk_hash}_{config_hash}"


def load_fingerprint(index_dir: Path) -> Optional[str]:
    """Load saved fingerprint from index directory."""
    fp_path = index_dir / "index_fingerprint.txt"
    if fp_path.exists():
        return fp_path.read_text().strip()
    return None


def save_fingerprint(index_dir: Path, fingerprint: str):
    """Save fingerprint to index directory."""
    fp_path = index_dir / "index_fingerprint.txt"
    fp_path.write_text(fingerprint)


console = Console()


@dataclass
class IndexConfig:
    """Configuration for index building."""
    # Dense index
    dense_enabled: bool = True
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    faiss_index_type: str = "Flat"
    embedding_batch_size: int = 32
    normalize_embeddings: bool = True

    # Sparse index
    sparse_enabled: bool = True
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    # General
    show_progress: bool = True
    save_indices: bool = True


@dataclass
class IndexBuildResult:
    """Result from building indices."""
    success: bool = True
    num_chunks: int = 0
    faiss_build_time: float = 0.0
    bm25_build_time: float = 0.0
    total_time: float = 0.0
    faiss_index: Optional[FAISSIndex] = None
    bm25_index: Optional[BM25Index] = None
    errors: list[str] = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []


def estimate_index_time(
    num_chunks: int,
    config: IndexConfig,
) -> tuple[float, list[dict]]:
    """
    Estimate time to build indices.

    Returns:
        Tuple of (total_seconds, breakdown)
    """
    breakdown = []

    if config.dense_enabled:
        faiss_time, explanation = estimate_faiss_build_time(
            num_chunks,
            config.embedding_model,
        )
        breakdown.append({
            "stage": "FAISS (embeddings + index)",
            "seconds": faiss_time,
            "reason": explanation,
        })

    if config.sparse_enabled:
        bm25_time = estimate_bm25_build_time(num_chunks)
        breakdown.append({
            "stage": "BM25 index",
            "seconds": bm25_time,
            "reason": f"{num_chunks} chunks × 0.001s/chunk",
        })

    total = sum(b["seconds"] for b in breakdown)
    return total, breakdown


def print_index_time_budget(num_chunks: int, config: IndexConfig):
    """Print time budget before building indices."""
    total, breakdown = estimate_index_time(num_chunks, config)

    table = Table(title="Index Build Time Budget")
    table.add_column("Stage", style="cyan")
    table.add_column("Est. Time", style="yellow")
    table.add_column("Notes", style="dim")

    for item in breakdown:
        table.add_row(
            item["stage"],
            f"{item['seconds']:.1f}s",
            item["reason"],
        )

    table.add_row("─" * 25, "─" * 10, "─" * 40)
    table.add_row("TOTAL", f"{total:.1f}s", "")

    console.print(table)


def load_chunks_from_jsonl(path: Path) -> list[dict]:
    """Load chunks from a JSONL file."""
    chunks = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def load_chunks_from_dir(chunks_dir: Path) -> list[dict]:
    """Load all chunks from JSONL files in a directory."""
    chunks_dir = Path(chunks_dir)
    all_chunks = []

    for jsonl_file in chunks_dir.glob("**/*_chunks.jsonl"):
        file_chunks = load_chunks_from_jsonl(jsonl_file)
        all_chunks.extend(file_chunks)
        logger.debug(f"Loaded {len(file_chunks)} chunks from {jsonl_file.name}")

    return all_chunks


def build_indices(
    chunks: list[dict],
    output_dir: Path,
    config: Optional[IndexConfig] = None,
    show_budget: bool = True,
    force_rebuild: bool = False,
) -> IndexBuildResult:
    """
    Build FAISS and BM25 indices from chunks.

    Args:
        chunks: List of chunk dictionaries with 'text' and 'chunk_id' fields
        output_dir: Directory to save indices
        config: Index configuration
        show_budget: Whether to print time budget
        force_rebuild: If True, rebuild even if cached indices exist

    Returns:
        IndexBuildResult with built indices
    """
    if config is None:
        config = IndexConfig()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = IndexBuildResult(num_chunks=len(chunks))
    start_time = time.perf_counter()

    if not chunks:
        logger.warning("No chunks provided for indexing")
        result.success = False
        result.errors.append("No chunks provided")
        return result

    # Check fingerprint for cache reuse
    current_fp = compute_index_fingerprint(chunks, config)
    saved_fp = load_fingerprint(output_dir)

    if not force_rebuild and saved_fp == current_fp:
        # Try to load cached indices
        logger.info(f"Index fingerprint match, loading cached indices...")
        faiss_index, bm25_index, _ = load_indices(output_dir, config)

        if faiss_index or bm25_index:
            result.faiss_index = faiss_index
            result.bm25_index = bm25_index
            result.total_time = time.perf_counter() - start_time
            logger.info(f"Loaded cached indices in {result.total_time:.2f}s (skipped rebuild)")

            # Save chunk_lookup even when using cached indices
            if config.save_indices:
                chunk_lookup = {c['chunk_id']: c for c in chunks}
                lookup_path = output_dir / "chunk_lookup.json"
                with open(lookup_path, 'w', encoding='utf-8') as f:
                    json.dump(chunk_lookup, f, ensure_ascii=False)

            return result

    if show_budget:
        print_index_time_budget(len(chunks), config)
        console.print()

    # Build BM25 index (fast)
    if config.sparse_enabled:
        logger.info("Building BM25 index...")
        try:
            bm25_config = BM25Config(k1=config.bm25_k1, b=config.bm25_b)
            bm25_index = BM25Index(bm25_config)
            result.bm25_build_time = bm25_index.build(chunks)
            result.bm25_index = bm25_index

            if config.save_indices:
                bm25_path = output_dir / "bm25_index.pkl"
                bm25_index.save(bm25_path)
                logger.info(f"Saved BM25 index to {bm25_path}")

        except Exception as e:
            logger.error(f"Failed to build BM25 index: {e}")
            result.errors.append(f"BM25: {e}")

    # Build FAISS index (slower)
    if config.dense_enabled:
        logger.info("Building FAISS index...")
        try:
            faiss_config = FAISSConfig(
                model_name=config.embedding_model,
                index_type=config.faiss_index_type,
                batch_size=config.embedding_batch_size,
                normalize=config.normalize_embeddings,
                show_progress=config.show_progress,
            )
            faiss_index = FAISSIndex(faiss_config)
            result.faiss_build_time = faiss_index.build(chunks)
            result.faiss_index = faiss_index

            if config.save_indices:
                faiss_path = output_dir / "faiss_index"
                faiss_index.save(faiss_path)
                logger.info(f"Saved FAISS index to {faiss_path}")

        except Exception as e:
            logger.error(f"Failed to build FAISS index: {e}")
            result.errors.append(f"FAISS: {e}")

    result.total_time = time.perf_counter() - start_time

    # Save chunk lookup for retrieval
    if config.save_indices:
        chunk_lookup = {c['chunk_id']: c for c in chunks}
        lookup_path = output_dir / "chunk_lookup.json"
        with open(lookup_path, 'w', encoding='utf-8') as f:
            json.dump(chunk_lookup, f, ensure_ascii=False)
        logger.info(f"Saved chunk lookup to {lookup_path}")

        # Save fingerprint for cache reuse
        save_fingerprint(output_dir, current_fp)
        logger.debug(f"Saved index fingerprint: {current_fp}")

    # Print summary
    _print_build_summary(result)

    result.success = len(result.errors) == 0
    return result


def _print_build_summary(result: IndexBuildResult):
    """Print build summary table."""
    table = Table(title="Index Build Summary")
    table.add_column("Index", style="cyan")
    table.add_column("Time", style="green")
    table.add_column("Status")

    if result.faiss_index:
        table.add_row(
            "FAISS (dense)",
            f"{result.faiss_build_time:.2f}s",
            "✓ Built",
        )
    else:
        table.add_row("FAISS", "-", "✗ Not built")

    if result.bm25_index:
        table.add_row(
            "BM25 (sparse)",
            f"{result.bm25_build_time:.2f}s",
            "✓ Built",
        )
    else:
        table.add_row("BM25", "-", "✗ Not built")

    table.add_row("─" * 15, "─" * 10, "─" * 12)
    table.add_row(
        f"Total ({result.num_chunks} chunks)",
        f"{result.total_time:.2f}s",
        "",
    )

    console.print(table)


def load_indices(
    index_dir: Path,
    config: Optional[IndexConfig] = None,
) -> tuple[Optional[FAISSIndex], Optional[BM25Index], dict]:
    """
    Load saved indices from disk.

    Returns:
        Tuple of (faiss_index, bm25_index, chunk_lookup)
    """
    if config is None:
        config = IndexConfig()

    index_dir = Path(index_dir)

    faiss_index = None
    bm25_index = None
    chunk_lookup = {}

    # Load FAISS
    if config.dense_enabled:
        faiss_path = index_dir / "faiss_index"
        if faiss_path.with_suffix('.faiss').exists():
            try:
                faiss_index = FAISSIndex()
                faiss_index.load(faiss_path)
                logger.info(f"Loaded FAISS index from {faiss_path}")
            except Exception as e:
                logger.warning(f"Failed to load FAISS index: {e}")

    # Load BM25
    if config.sparse_enabled:
        bm25_path = index_dir / "bm25_index.pkl"
        if bm25_path.exists():
            try:
                bm25_index = BM25Index()
                bm25_index.load(bm25_path)
                logger.info(f"Loaded BM25 index from {bm25_path}")
            except Exception as e:
                logger.warning(f"Failed to load BM25 index: {e}")

    # Load chunk lookup
    lookup_path = index_dir / "chunk_lookup.json"
    if lookup_path.exists():
        with open(lookup_path, 'r', encoding='utf-8') as f:
            chunk_lookup = json.load(f)
        logger.info(f"Loaded {len(chunk_lookup)} chunks from lookup")

    return faiss_index, bm25_index, chunk_lookup
