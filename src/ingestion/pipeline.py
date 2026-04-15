"""Main ingestion pipeline for PDF processing."""

import json
import time
import signal
import threading
from pathlib import Path
from typing import Any, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from .docling_ingest import docling_convert, estimate_docling_time, update_docling_timing_stats
from .marker_ingest import marker_convert, marker_convert_simple, estimate_marker_time
from .ocr_tesseract import tesseract_ocr, estimate_tesseract_time
from .ocr_paddle import paddle_ocr, estimate_paddle_time
from .cleanup import cleanup_text, CleanupStats
from .structure_chunker import chunk_document, ChunkingConfig, Chunk, ChunkingStats
from .confidence import compute_confidence, ConfidenceReport, ConfidenceThresholds
from .cache import (
    file_sha256,
    get_cached_run_for_pdf,
    save_run_meta,
    load_cached_chunks,
    load_run_meta,
)
from .pdf_utils import (
    get_pdf_page_count,
    truncated_pdf_context,
    extract_text_pymupdf,
)


console = Console()


@dataclass
class PipelineConfig:
    """Configuration for the ingestion pipeline."""
    # Converter settings
    primary_converter: str = "auto"  # auto, docling, marker, pymupdf
    fallback_converter: str = "marker"

    # Docling-specific settings
    docling_enable_ocr: bool = False  # Disable by default to prevent model downloads

    # OCR settings (standalone Tesseract/Paddle, used if confidence low)
    ocr_enabled: bool = False  # Disable by default for offline operation
    ocr_engine: str = "tesseract"  # tesseract or paddle
    ocr_dpi: int = 220
    ocr_language: str = "eng"
    ocr_timeout_per_page: int = 30

    # Confidence thresholds
    confidence_threshold: float = 0.55

    # Cleanup settings
    remove_headers_footers: bool = True
    remove_page_numbers: bool = True
    dehyphenate: bool = True

    # Chunking settings
    chunking_strategy: str = "structure_aware"
    max_chunk_chars: int = 1500
    min_chunk_chars: int = 100
    overlap_chars: int = 150

    # Output settings
    save_intermediate: bool = True

    # Cache settings
    cache_reuse: bool = False  # Enable cache reuse (True for quick mode)

    # Quick mode settings (only apply when quick_mode=True)
    quick_mode: bool = False
    quick_max_pages_per_pdf: int = 25  # Max pages to process per PDF
    quick_max_seconds_per_pdf: int = 240  # Hard timeout per PDF


@dataclass
class StageTimingData:
    """Timing data for a single pipeline stage."""
    name: str
    estimated_seconds: float = 0.0
    actual_seconds: float = 0.0
    success: bool = True
    error: Optional[str] = None


@dataclass
class PipelineResult:
    """Result from processing a single PDF."""
    pdf_path: str
    run_id: str
    success: bool = False

    # Outputs
    markdown_text: str = ""
    cleaned_text: str = ""
    chunks: list[Chunk] = field(default_factory=list)

    # Metadata
    converter_used: str = ""
    ocr_used: bool = False
    ocr_engine: Optional[str] = None
    page_count: int = 0
    pages_processed: int = 0  # Actual pages processed (may be less due to cap)

    # Cache info
    cache_hit: bool = False
    cached_run_path: Optional[str] = None

    # Reports
    confidence: Optional[ConfidenceReport] = None
    cleanup_stats: Optional[CleanupStats] = None
    chunking_stats: Optional[ChunkingStats] = None

    # Timing
    stage_timings: list[StageTimingData] = field(default_factory=list)
    total_time: float = 0.0
    timeout_exceeded: bool = False

    # Errors
    errors: list[str] = field(default_factory=list)


class TimeoutError(Exception):
    """Raised when processing exceeds time limit."""
    pass


def estimate_pipeline_time(
    pdf_path: Path,
    config: PipelineConfig,
) -> tuple[float, list[dict]]:
    """
    Estimate total pipeline time for a PDF.

    Returns:
        Tuple of (total_seconds, breakdown list)
    """
    pages = get_pdf_page_count(pdf_path)
    if pages == 0:
        size_mb = pdf_path.stat().st_size / (1024 * 1024)
        pages = max(1, int(size_mb * 50))

    # Apply page cap for quick mode
    if config.quick_mode and config.quick_max_pages_per_pdf > 0:
        pages = min(pages, config.quick_max_pages_per_pdf)

    breakdown = []

    # Conversion estimate
    if config.primary_converter in ("docling", "auto"):
        conv_time = estimate_docling_time(pdf_path)
        # Adjust for page cap
        if config.quick_mode:
            conv_time = min(conv_time, pages * 15.0 + 30)  # Reduced cold start for truncated
        breakdown.append({
            "stage": "Conversion (Docling)",
            "seconds": conv_time,
            "reason": f"{pages} pages x ~15s/page + cold start"
        })
    else:
        conv_time = estimate_marker_time(pdf_path)
        breakdown.append({
            "stage": "Conversion (Marker/PyMuPDF)",
            "seconds": conv_time,
            "reason": f"{pages} pages x ~2s/page"
        })

    # OCR estimate (if might be needed)
    if config.ocr_enabled:
        if config.ocr_engine == "tesseract":
            ocr_time = estimate_tesseract_time(pdf_path, config.ocr_dpi)
        else:
            ocr_time = estimate_paddle_time(pdf_path, config.ocr_dpi)
        breakdown.append({
            "stage": f"OCR ({config.ocr_engine}) [if needed]",
            "seconds": ocr_time,
            "reason": f"{pages} pages x ~{ocr_time/max(pages,1):.1f}s/page @ {config.ocr_dpi} DPI"
        })

    # Cleanup + chunking (fast)
    cleanup_time = pages * 0.01
    breakdown.append({
        "stage": "Cleanup + Chunking",
        "seconds": cleanup_time,
        "reason": f"{pages} pages x 0.01s/page"
    })

    total = sum(b["seconds"] for b in breakdown)

    # Cap at quick mode timeout
    if config.quick_mode and config.quick_max_seconds_per_pdf > 0:
        total = min(total, config.quick_max_seconds_per_pdf)

    return total, breakdown


def print_time_budget(pdf_path: Path, config: PipelineConfig):
    """Print a time budget table before processing."""
    total, breakdown = estimate_pipeline_time(pdf_path, config)

    title = f"Time Budget: {pdf_path.name}"
    if config.quick_mode:
        title += f" [QUICK: max {config.quick_max_pages_per_pdf}p, {config.quick_max_seconds_per_pdf}s]"

    table = Table(title=title)
    table.add_column("Stage", style="cyan")
    table.add_column("Est. Time", style="yellow")
    table.add_column("Notes", style="dim")

    for item in breakdown:
        table.add_row(
            item["stage"],
            f"{item['seconds']:.1f}s",
            item["reason"]
        )

    table.add_row("-" * 20, "-" * 10, "-" * 30)
    table.add_row("TOTAL (max)", f"{total:.1f}s", "If OCR needed")

    console.print(table)


def _check_cache(
    pdf_path: Path,
    runs_dir: Path,
    force_reingest: bool,
    required_pages: Optional[int] = None,
) -> Optional[str]:
    """
    Check for cached run.

    Returns:
        Path to cached run folder if found and should be used, None otherwise.
    """
    if force_reingest:
        logger.debug(f"Force reingest: skipping cache check for {pdf_path.name}")
        return None

    cached_run = get_cached_run_for_pdf(str(pdf_path), str(runs_dir), required_pages)
    return cached_run


def _load_from_cache(
    cached_run_path: str,
    pdf_path: Path,
    run_id: str,
) -> PipelineResult:
    """Load a PipelineResult from a cached run."""
    cached_path = Path(cached_run_path)

    result = PipelineResult(
        pdf_path=str(pdf_path),
        run_id=run_id,
        cache_hit=True,
        cached_run_path=cached_run_path,
    )

    # Load run metadata
    meta = load_run_meta(cached_path)
    if meta:
        result.page_count = meta.page_count
        result.pages_processed = meta.pages_processed
        result.converter_used = meta.engine
        result.success = meta.success

    # Load chunks
    chunks_data = load_cached_chunks(cached_path)

    # Convert to Chunk objects
    for chunk_dict in chunks_data:
        try:
            chunk = Chunk(**chunk_dict)
            result.chunks.append(chunk)
        except Exception as e:
            logger.debug(f"Failed to load chunk: {e}")

    # Load markdown if available
    md_files = list(cached_path.glob("*_cleaned.md"))
    if md_files:
        result.cleaned_text = md_files[0].read_text(encoding='utf-8')

    md_raw_files = list(cached_path.glob("*_extracted.md"))
    if md_raw_files:
        result.markdown_text = md_raw_files[0].read_text(encoding='utf-8')

    logger.info(f"Cache hit: loaded {len(result.chunks)} chunks from {cached_run_path}")
    return result


def ingest_pdf(
    pdf_path: Path,
    output_dir: Path,
    config: Optional[PipelineConfig] = None,
    run_id: Optional[str] = None,
    show_progress: bool = True,
    force_reingest: bool = False,
) -> PipelineResult:
    """
    Process a single PDF through the ingestion pipeline.

    Steps:
    1. Check cache (if cache_reuse enabled and not force_reingest)
    2. Try primary converter (Docling or Marker)
    3. Check confidence; fallback to alternative converter if needed
    4. Run OCR if confidence still low
    5. Cleanup extracted text
    6. Chunk document
    7. Save outputs and run_meta.json

    Args:
        pdf_path: Path to PDF file
        output_dir: Base output directory
        config: Pipeline configuration
        run_id: Optional run identifier
        show_progress: Whether to show progress bar
        force_reingest: Skip cache and re-process

    Returns:
        PipelineResult with all outputs and metadata
    """
    if config is None:
        config = PipelineConfig()

    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    runs_dir = output_dir / "runs"

    # Get page count early
    total_pages = get_pdf_page_count(pdf_path)

    # Determine pages to process
    pages_to_process = total_pages
    if config.quick_mode and config.quick_max_pages_per_pdf > 0:
        pages_to_process = min(total_pages, config.quick_max_pages_per_pdf)

    # === CACHE CHECK ===
    if config.cache_reuse and not force_reingest:
        cached_run = _check_cache(
            pdf_path,
            runs_dir,
            force_reingest,
            required_pages=pages_to_process if config.quick_mode else None,
        )
        if cached_run:
            result = _load_from_cache(cached_run, pdf_path, run_id)
            result.total_time = 0.0  # Instant from cache
            return result

    # Create output directory for this PDF
    pdf_output_dir = output_dir / "runs" / run_id / pdf_path.stem
    pdf_output_dir.mkdir(parents=True, exist_ok=True)

    result = PipelineResult(
        pdf_path=str(pdf_path),
        run_id=run_id,
        page_count=total_pages,
    )

    pipeline_start = time.perf_counter()
    pdf_hash = None

    # Compute hash for caching
    try:
        pdf_hash = file_sha256(str(pdf_path))
    except Exception as e:
        logger.warning(f"Failed to hash PDF: {e}")

    # === TIMEOUT WRAPPER FOR QUICK MODE ===
    timeout_seconds = None
    if config.quick_mode and config.quick_max_seconds_per_pdf > 0:
        timeout_seconds = config.quick_max_seconds_per_pdf

    try:
        if show_progress:
            print_time_budget(pdf_path, config)

        # === PAGE CAP: Use truncated PDF if needed ===
        use_page_cap = config.quick_mode and pages_to_process < total_pages

        if use_page_cap:
            logger.info(f"Quick mode: capping {pdf_path.name} to {pages_to_process}/{total_pages} pages")

        with truncated_pdf_context(pdf_path, pages_to_process) as (working_pdf, actual_pages, was_truncated):
            result.pages_processed = actual_pages

            # Stage 1: Primary conversion with timeout check
            stage_start = time.perf_counter()
            md_text, json_obj, meta = "", {}, None

            # Check timeout before starting
            if timeout_seconds and (time.perf_counter() - pipeline_start) > timeout_seconds:
                raise TimeoutError(f"Timeout before conversion: {timeout_seconds}s exceeded")

            if config.primary_converter in ("docling", "auto"):
                est_time = estimate_docling_time(working_pdf)
                logger.info(f"Trying Docling (estimated {est_time:.1f}s, ocr={config.docling_enable_ocr})...")

                md_text, json_obj, meta = docling_convert(
                    working_pdf,
                    pdf_output_dir,
                    enable_ocr=config.docling_enable_ocr,
                )

                if meta and meta.success:
                    result.converter_used = "docling"
                    result.pages_processed = meta.pages
                    update_docling_timing_stats(meta.pages, meta.conversion_time)
                else:
                    logger.info("Docling failed, falling back...")

            # Check timeout
            if timeout_seconds and (time.perf_counter() - pipeline_start) > timeout_seconds:
                if md_text:
                    logger.warning(f"Timeout after Docling, saving partial results")
                    raise TimeoutError(f"Timeout after conversion: {timeout_seconds}s exceeded")
                raise TimeoutError(f"Timeout during conversion: {timeout_seconds}s exceeded")

            if not md_text and config.primary_converter in ("marker", "auto"):
                est_time = estimate_marker_time(working_pdf)
                logger.info(f"Trying Marker (estimated {est_time:.1f}s)...")

                try:
                    md_text, json_obj, meta = marker_convert(working_pdf, pdf_output_dir)
                    if meta and meta.success:
                        result.converter_used = "marker"
                        result.pages_processed = meta.pages
                except Exception as e:
                    logger.warning(f"Marker failed: {e}, using PyMuPDF fallback")

            if not md_text:
                logger.info("Using PyMuPDF fallback...")
                md_text, pages_done = extract_text_pymupdf(working_pdf, pages_to_process)
                result.converter_used = "pymupdf"
                result.pages_processed = pages_done

            stage_time = time.perf_counter() - stage_start
            result.stage_timings.append(StageTimingData(
                name="conversion",
                estimated_seconds=estimate_docling_time(pdf_path),
                actual_seconds=stage_time,
                success=bool(md_text),
            ))

            result.markdown_text = md_text

            # Check timeout
            if timeout_seconds and (time.perf_counter() - pipeline_start) > timeout_seconds:
                raise TimeoutError(f"Timeout after conversion: {timeout_seconds}s exceeded")

            # Stage 2: Confidence check
            stage_start = time.perf_counter()
            thresholds = ConfidenceThresholds(min_confidence=config.confidence_threshold)
            confidence_report = compute_confidence(md_text, json_obj, meta, thresholds)
            result.confidence = confidence_report

            result.stage_timings.append(StageTimingData(
                name="confidence_check",
                estimated_seconds=0.1,
                actual_seconds=time.perf_counter() - stage_start,
            ))

            # Stage 3: OCR if needed (skip in quick mode to save time)
            if confidence_report.needs_ocr and config.ocr_enabled and not config.quick_mode:
                stage_start = time.perf_counter()

                if config.ocr_engine == "paddle":
                    est_time = estimate_paddle_time(working_pdf, config.ocr_dpi)
                    logger.info(f"Running PaddleOCR (estimated {est_time:.1f}s)...")
                    md_text, json_obj, ocr_meta = paddle_ocr(
                        working_pdf,
                        pdf_output_dir,
                        dpi=config.ocr_dpi,
                        language=config.ocr_language,
                    )
                else:
                    est_time = estimate_tesseract_time(working_pdf, config.ocr_dpi)
                    logger.info(f"Running Tesseract OCR (estimated {est_time:.1f}s)...")
                    md_text, json_obj, ocr_meta = tesseract_ocr(
                        working_pdf,
                        pdf_output_dir,
                        dpi=config.ocr_dpi,
                        language=config.ocr_language,
                        timeout_per_page=config.ocr_timeout_per_page,
                    )

                if ocr_meta and ocr_meta.success:
                    result.ocr_used = True
                    result.ocr_engine = config.ocr_engine
                    result.markdown_text = md_text

                    confidence_report = compute_confidence(md_text, json_obj, ocr_meta, thresholds)
                    result.confidence = confidence_report

                result.stage_timings.append(StageTimingData(
                    name=f"ocr_{config.ocr_engine}",
                    estimated_seconds=est_time,
                    actual_seconds=time.perf_counter() - stage_start,
                    success=result.ocr_used,
                ))

            # Check timeout
            if timeout_seconds and (time.perf_counter() - pipeline_start) > timeout_seconds:
                raise TimeoutError(f"Timeout before cleanup: {timeout_seconds}s exceeded")

            # Stage 4: Cleanup
            stage_start = time.perf_counter()
            cleaned_text, cleanup_stats = cleanup_text(
                md_text,
                remove_headers_footers=config.remove_headers_footers,
                remove_page_numbers=config.remove_page_numbers,
                dehyphenate=config.dehyphenate,
            )
            result.cleaned_text = cleaned_text
            result.cleanup_stats = cleanup_stats

            result.stage_timings.append(StageTimingData(
                name="cleanup",
                estimated_seconds=0.1,
                actual_seconds=time.perf_counter() - stage_start,
            ))

            # Stage 5: Chunking
            stage_start = time.perf_counter()
            chunking_config = ChunkingConfig(
                strategy=config.chunking_strategy,
                max_chunk_chars=config.max_chunk_chars,
                min_chunk_chars=config.min_chunk_chars,
                overlap_chars=config.overlap_chars,
                pdf_sha256=pdf_hash,  # Pass PDF hash for deterministic chunk IDs
            )

            chunks, chunking_stats = chunk_document(
                cleaned_text,
                pdf_path.name,
                chunking_config,
            )
            result.chunks = chunks
            result.chunking_stats = chunking_stats

            result.stage_timings.append(StageTimingData(
                name="chunking",
                estimated_seconds=0.1,
                actual_seconds=time.perf_counter() - stage_start,
            ))

            # Stage 6: Save outputs
            if config.save_intermediate:
                _save_outputs(pdf_output_dir, pdf_path.stem, result)

            result.success = True

    except TimeoutError as e:
        logger.warning(f"Quick timeout: {pdf_path.name} exceeded {timeout_seconds}s")
        result.timeout_exceeded = True
        result.errors.append(str(e))

        # Try to use cache as fallback
        if config.cache_reuse:
            cached_run = get_cached_run_for_pdf(str(pdf_path), str(runs_dir))
            if cached_run:
                logger.info(f"Timeout fallback: using cached run for {pdf_path.name}")
                cached_result = _load_from_cache(cached_run, pdf_path, run_id)
                cached_result.timeout_exceeded = True
                cached_result.total_time = time.perf_counter() - pipeline_start
                return cached_result

        # Save partial results if we have any
        if result.markdown_text or result.chunks:
            logger.info(f"Saving partial results for {pdf_path.name}")
            if config.save_intermediate:
                _save_outputs(pdf_output_dir, pdf_path.stem, result)
            result.success = True  # Partial success
        else:
            result.success = False

    except Exception as e:
        logger.error(f"Pipeline failed for {pdf_path}: {e}")
        result.errors.append(str(e))
        result.success = False

    result.total_time = time.perf_counter() - pipeline_start

    # Save run metadata for caching
    if pdf_hash and config.save_intermediate:
        try:
            save_run_meta(
                run_folder=pdf_output_dir,
                pdf_path=pdf_path,
                pdf_sha256=pdf_hash,
                engine=result.converter_used,
                config={
                    "primary_converter": config.primary_converter,
                    "quick_mode": config.quick_mode,
                    "max_pages": config.quick_max_pages_per_pdf if config.quick_mode else None,
                },
                page_count=result.page_count,
                pages_processed=result.pages_processed,
                run_id=run_id,
                success=result.success,
                error=result.errors[0] if result.errors else None,
            )
        except Exception as e:
            logger.warning(f"Failed to save run metadata: {e}")

    # Log timing summary
    _log_timing_summary(result)

    return result


def ingest_batch(
    pdf_dir: Path,
    output_dir: Path,
    config: Optional[PipelineConfig] = None,
    limit: Optional[int] = None,
    run_id: Optional[str] = None,
    force_reingest: bool = False,
) -> list[PipelineResult]:
    """
    Process multiple PDFs through the ingestion pipeline.

    Args:
        pdf_dir: Directory containing PDFs
        output_dir: Base output directory
        config: Pipeline configuration
        limit: Maximum number of PDFs to process
        run_id: Optional run identifier
        force_reingest: Skip cache for all PDFs

    Returns:
        List of PipelineResult for each PDF
    """
    if config is None:
        config = PipelineConfig()

    if run_id is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    pdf_dir = Path(pdf_dir)
    output_dir = Path(output_dir)

    # Find all PDFs
    pdf_files = list(pdf_dir.glob("*.pdf"))
    if limit:
        pdf_files = pdf_files[:limit]

    if not pdf_files:
        logger.warning(f"No PDFs found in {pdf_dir}")
        return []

    logger.info(f"Found {len(pdf_files)} PDFs to process")

    # Estimate total time
    total_estimate = 0
    for pdf in pdf_files:
        est, _ = estimate_pipeline_time(pdf, config)
        total_estimate += est

    mode_str = "[QUICK]" if config.quick_mode else "[FULL]"
    console.print(f"\n[bold]Batch Processing {mode_str}: {len(pdf_files)} PDFs[/bold]")
    console.print(f"Estimated total time: {total_estimate:.0f}s ({total_estimate/60:.1f} min)")
    if config.cache_reuse:
        console.print("[dim]Cache reuse: enabled[/dim]")
    console.print()

    results = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Processing PDFs...", total=len(pdf_files))

        for pdf_path in pdf_files:
            progress.update(task, description=f"Processing {pdf_path.name}")

            result = ingest_pdf(
                pdf_path,
                output_dir,
                config,
                run_id,
                show_progress=False,
                force_reingest=force_reingest,
            )
            results.append(result)

            progress.advance(task)

    # Summary
    successful = sum(1 for r in results if r.success)
    cache_hits = sum(1 for r in results if r.cache_hit)
    timeouts = sum(1 for r in results if r.timeout_exceeded)
    total_time = sum(r.total_time for r in results)

    console.print(f"\n[bold]Batch Complete[/bold]")
    console.print(f"Processed: {successful}/{len(results)} successful")
    if cache_hits:
        console.print(f"Cache hits: {cache_hits}")
    if timeouts:
        console.print(f"Timeouts: {timeouts}")
    console.print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")

    return results


def _save_outputs(output_dir: Path, stem: str, result: PipelineResult):
    """Save all outputs for a processed PDF."""
    output_dir = Path(output_dir)

    # Save extracted markdown
    if result.markdown_text:
        (output_dir / f"{stem}_extracted.md").write_text(
            result.markdown_text, encoding='utf-8'
        )

    # Save cleaned markdown
    if result.cleaned_text:
        (output_dir / f"{stem}_cleaned.md").write_text(
            result.cleaned_text, encoding='utf-8'
        )

    # Save chunks as JSONL
    if result.chunks:
        chunks_path = output_dir / f"{stem}_chunks.jsonl"
        with open(chunks_path, 'w', encoding='utf-8') as f:
            for chunk in result.chunks:
                f.write(chunk.model_dump_json() + '\n')

    # Save manifest with all metadata
    manifest = {
        "pdf_path": result.pdf_path,
        "run_id": result.run_id,
        "success": result.success,
        "converter_used": result.converter_used,
        "ocr_used": result.ocr_used,
        "ocr_engine": result.ocr_engine,
        "page_count": result.page_count,
        "pages_processed": result.pages_processed,
        "chunk_count": len(result.chunks),
        "cache_hit": result.cache_hit,
        "timeout_exceeded": result.timeout_exceeded,
        "confidence": asdict(result.confidence) if result.confidence else None,
        "cleanup_stats": asdict(result.cleanup_stats) if result.cleanup_stats else None,
        "chunking_stats": asdict(result.chunking_stats) if result.chunking_stats else None,
        "stage_timings": [asdict(t) for t in result.stage_timings],
        "total_time": result.total_time,
        "errors": result.errors,
    }

    (output_dir / f"{stem}_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding='utf-8'
    )


def _log_timing_summary(result: PipelineResult):
    """Log a summary of stage timings."""
    if result.cache_hit:
        console.print(f"[green]Cache hit[/green]: {Path(result.pdf_path).name} -> {result.cached_run_path}")
        return

    title = f"Timing Summary: {Path(result.pdf_path).name}"
    if result.timeout_exceeded:
        title += " [TIMEOUT]"

    table = Table(title=title)
    table.add_column("Stage", style="cyan")
    table.add_column("Estimated", style="yellow")
    table.add_column("Actual", style="green")
    table.add_column("Status")

    for timing in result.stage_timings:
        status = "[green]OK[/green]" if timing.success else "[red]FAIL[/red]"
        table.add_row(
            timing.name,
            f"{timing.estimated_seconds:.1f}s",
            f"{timing.actual_seconds:.1f}s",
            status,
        )

    table.add_row("-" * 15, "-" * 10, "-" * 10, "-" * 6)
    total_status = "[yellow]TIMEOUT[/yellow]" if result.timeout_exceeded else ""
    table.add_row("TOTAL", "", f"{result.total_time:.1f}s", total_status)

    console.print(table)
