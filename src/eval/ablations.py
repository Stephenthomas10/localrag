"""Ablation study runner for comparing pipeline configurations."""

import json
import csv
import time
from pathlib import Path
from typing import Optional, Any
from dataclasses import dataclass, field, asdict
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from ..ingestion.pipeline import PipelineConfig, ingest_batch
from ..retrieval.index_build import build_indices, IndexConfig
from ..retrieval.fusion_rrf import HybridRetriever
from .question_schema import QuestionSet, load_questions
from .evaluate import run_evaluation, EvalConfig, EvalResult


console = Console()


@dataclass
class AblationConfig:
    """Configuration for an ablation study."""
    name: str
    description: str = ""

    # Ingestion settings
    primary_converter: str = "auto"
    ocr_engine: str = "tesseract"

    # Chunking settings
    chunking_strategy: str = "structure_aware"
    max_chunk_chars: int = 1500

    # Retrieval settings
    dense_enabled: bool = True
    sparse_enabled: bool = True
    retrieval_mode: str = "hybrid"

    # Evaluation settings
    k_values: list[int] = field(default_factory=lambda: [1, 3, 5, 10])


@dataclass
class AblationResult:
    """Result from a single ablation run."""
    config: AblationConfig
    eval_result: Optional[EvalResult] = None
    ingestion_time: float = 0.0
    indexing_time: float = 0.0
    eval_time: float = 0.0
    total_time: float = 0.0
    success: bool = True
    error: Optional[str] = None


def run_ablations(
    ablation_configs: list[AblationConfig],
    pdf_dir: Path,
    questions_path: Path,
    output_dir: Path,
    pdf_limit: Optional[int] = None,
    question_limit: Optional[int] = None,
    skip_ingestion: bool = False,
) -> list[AblationResult]:
    """
    Run multiple ablation studies.

    Args:
        ablation_configs: List of ablation configurations to test
        pdf_dir: Directory containing PDFs
        questions_path: Path to questions JSONL
        output_dir: Base output directory
        pdf_limit: Limit on PDFs to process
        question_limit: Limit on questions to evaluate
        skip_ingestion: Skip ingestion if chunks already exist

    Returns:
        List of AblationResult
    """
    pdf_dir = Path(pdf_dir)
    questions_path = Path(questions_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load questions
    questions = load_questions(questions_path)
    if question_limit:
        questions.questions = questions.questions[:question_limit]
    logger.info(f"Loaded {len(questions.questions)} questions for ablation")

    # Estimate total time
    total_estimate = _estimate_ablation_time(
        len(ablation_configs),
        pdf_limit or 50,
        len(questions.questions),
    )
    console.print(f"\n[bold]Ablation Study[/bold]")
    console.print(f"Configurations: {len(ablation_configs)}")
    console.print(f"Estimated total time: {total_estimate/60:.1f} min")
    console.print()

    results = []

    for i, config in enumerate(ablation_configs, 1):
        console.print(f"\n[bold cyan]Ablation {i}/{len(ablation_configs)}: {config.name}[/bold cyan]")

        result = _run_single_ablation(
            config,
            pdf_dir,
            questions,
            output_dir / config.name,
            pdf_limit,
            skip_ingestion,
        )
        results.append(result)

        if result.success:
            console.print(f"[green]✓ Completed in {result.total_time:.1f}s[/green]")
        else:
            console.print(f"[red]✗ Failed: {result.error}[/red]")

    # Save comparison
    _save_ablation_comparison(results, output_dir)

    # Print summary
    _print_ablation_summary(results)

    return results


def _run_single_ablation(
    config: AblationConfig,
    pdf_dir: Path,
    questions: QuestionSet,
    output_dir: Path,
    pdf_limit: Optional[int],
    skip_ingestion: bool,
) -> AblationResult:
    """Run a single ablation configuration."""
    result = AblationResult(config=config)
    start_time = time.perf_counter()

    try:
        # Step 1: Ingestion (if needed)
        chunks_dir = output_dir / "chunks"

        if not skip_ingestion or not chunks_dir.exists():
            logger.info(f"Running ingestion for {config.name}...")

            pipeline_config = PipelineConfig(
                primary_converter=config.primary_converter,
                ocr_engine=config.ocr_engine,
                chunking_strategy=config.chunking_strategy,
                max_chunk_chars=config.max_chunk_chars,
            )

            ingest_start = time.perf_counter()
            ingest_results = ingest_batch(
                pdf_dir,
                output_dir,
                pipeline_config,
                limit=pdf_limit,
            )
            result.ingestion_time = time.perf_counter() - ingest_start

            # Collect chunks
            all_chunks = []
            for r in ingest_results:
                for chunk in r.chunks:
                    all_chunks.append(chunk.model_dump())

            # Save chunks
            chunks_dir.mkdir(parents=True, exist_ok=True)
            chunks_path = chunks_dir / "all_chunks.jsonl"
            with open(chunks_path, 'w', encoding='utf-8') as f:
                for chunk in all_chunks:
                    f.write(json.dumps(chunk) + '\n')
        else:
            # Load existing chunks
            all_chunks = []
            for jsonl_file in chunks_dir.glob("*.jsonl"):
                with open(jsonl_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            all_chunks.append(json.loads(line))
            logger.info(f"Loaded {len(all_chunks)} existing chunks")

        if not all_chunks:
            result.error = "No chunks produced"
            result.success = False
            return result

        # Step 2: Build indices
        logger.info(f"Building indices for {config.name}...")
        index_start = time.perf_counter()

        index_config = IndexConfig(
            dense_enabled=config.dense_enabled,
            sparse_enabled=config.sparse_enabled,
        )

        index_result = build_indices(
            all_chunks,
            output_dir / "indices",
            index_config,
            show_budget=False,
        )
        result.indexing_time = time.perf_counter() - index_start

        if not index_result.success:
            result.error = "Indexing failed"
            result.success = False
            return result

        # Step 3: Run evaluation
        logger.info(f"Running evaluation for {config.name}...")
        eval_start = time.perf_counter()

        # Build chunk lookup
        chunk_lookup = {c['chunk_id']: c for c in all_chunks}

        # Create retriever
        retriever = HybridRetriever(
            index_result.faiss_index,
            index_result.bm25_index,
        )

        eval_config = EvalConfig(
            k_values=config.k_values,
            retrieval_mode=config.retrieval_mode,
            verbose=False,
        )

        result.eval_result = run_evaluation(
            questions,
            retriever,
            chunk_lookup,
            eval_config,
            output_dir / "eval",
        )
        result.eval_time = time.perf_counter() - eval_start

        result.success = True

    except Exception as e:
        logger.error(f"Ablation {config.name} failed: {e}")
        result.error = str(e)
        result.success = False

    result.total_time = time.perf_counter() - start_time
    return result


def _estimate_ablation_time(
    num_configs: int,
    num_pdfs: int,
    num_questions: int,
) -> float:
    """Estimate total ablation time in seconds."""
    # Per config: ingestion + indexing + eval
    per_pdf = 10  # seconds for ingestion
    per_chunk = 0.025  # seconds for embedding
    per_question = 0.15  # seconds for eval

    est_chunks = num_pdfs * 50  # ~50 chunks per PDF

    per_config = (
        num_pdfs * per_pdf +
        est_chunks * per_chunk +
        num_questions * per_question
    )

    return num_configs * per_config


def _save_ablation_comparison(results: list[AblationResult], output_dir: Path):
    """Save ablation comparison to CSV."""
    csv_path = output_dir / "ablations.csv"

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        # Header
        writer.writerow([
            'name', 'converter', 'chunking', 'retrieval_mode',
            'precision@1', 'precision@5', 'recall@5', 'mrr',
            'groundedness', 'ingestion_time', 'indexing_time', 'eval_time',
            'total_time', 'success', 'error'
        ])

        # Data rows
        for r in results:
            agg = r.eval_result.aggregated if r.eval_result else None

            writer.writerow([
                r.config.name,
                r.config.primary_converter,
                r.config.chunking_strategy,
                r.config.retrieval_mode,
                agg.precision_at_k.get(1, 0) if agg else 0,
                agg.precision_at_k.get(5, 0) if agg else 0,
                agg.recall_at_k.get(5, 0) if agg else 0,
                agg.mrr if agg else 0,
                agg.groundedness if agg else 0,
                r.ingestion_time,
                r.indexing_time,
                r.eval_time,
                r.total_time,
                r.success,
                r.error or '',
            ])

    logger.info(f"Saved ablation comparison to {csv_path}")


def _print_ablation_summary(results: list[AblationResult]):
    """Print ablation summary table."""
    table = Table(title="Ablation Summary")
    table.add_column("Config", style="cyan")
    table.add_column("P@5", style="green")
    table.add_column("R@5", style="green")
    table.add_column("MRR", style="green")
    table.add_column("Time", style="yellow")
    table.add_column("Status")

    for r in results:
        agg = r.eval_result.aggregated if r.eval_result else None

        status = "✓" if r.success else f"✗ {r.error[:20]}"

        table.add_row(
            r.config.name,
            f"{agg.precision_at_k.get(5, 0):.3f}" if agg else "-",
            f"{agg.recall_at_k.get(5, 0):.3f}" if agg else "-",
            f"{agg.mrr:.3f}" if agg else "-",
            f"{r.total_time:.1f}s",
            status,
        )

    console.print(table)


def create_default_ablations() -> list[AblationConfig]:
    """Create default ablation configurations."""
    return [
        # Chunking ablations
        AblationConfig(
            name="fixed_chunking",
            description="Fixed-size chunking baseline",
            chunking_strategy="fixed_size",
            max_chunk_chars=1000,
        ),
        AblationConfig(
            name="structure_chunking",
            description="Structure-aware chunking",
            chunking_strategy="structure_aware",
            max_chunk_chars=1500,
        ),

        # Retrieval ablations
        AblationConfig(
            name="dense_only",
            description="Dense retrieval only (FAISS)",
            dense_enabled=True,
            sparse_enabled=False,
            retrieval_mode="dense",
        ),
        AblationConfig(
            name="sparse_only",
            description="Sparse retrieval only (BM25)",
            dense_enabled=False,
            sparse_enabled=True,
            retrieval_mode="sparse",
        ),
        AblationConfig(
            name="hybrid_rrf",
            description="Hybrid with RRF fusion",
            dense_enabled=True,
            sparse_enabled=True,
            retrieval_mode="hybrid",
        ),

        # Ingestion ablations
        AblationConfig(
            name="docling_pipeline",
            description="Docling converter",
            primary_converter="docling",
        ),
        AblationConfig(
            name="marker_pipeline",
            description="Marker converter",
            primary_converter="marker",
        ),
    ]
