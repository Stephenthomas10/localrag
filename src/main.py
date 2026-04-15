"""LocalRAG++ CLI - Layout-aware ingestion for offline PDF-RAG."""

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Literal
import typer
from rich.console import Console
from rich.table import Table
from loguru import logger

# Configure loguru
logger.remove()
logger.add(
    sys.stderr,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    level="INFO",
)

app = typer.Typer(
    name="localrag",
    help="LocalRAG++ - Layout-aware ingestion for offline PDF-RAG",
    no_args_is_help=True,
)

console = Console()


def load_config(config_path: Optional[Path]) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path("configs/default.yaml")

    if not config_path.exists():
        logger.warning(f"Config not found: {config_path}, using defaults")
        return {}

    import yaml
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


@app.command()
def ingest(
    pdf: Path = typer.Argument(..., help="Path to PDF file"),
    out: Path = typer.Option(
        Path("data/outputs"),
        "--out", "-o",
        help="Output directory"
    ),
    mode: str = typer.Option(
        "auto",
        "--mode", "-m",
        help="Conversion mode: auto, docling, marker, pymupdf"
    ),
    ocr: str = typer.Option(
        "tesseract",
        "--ocr",
        help="OCR engine: tesseract, paddle, none"
    ),
    force_reingest: bool = typer.Option(
        False,
        "--force-reingest",
        help="Skip cache and re-process even if cached run exists"
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config", "-c",
        help="Path to config YAML"
    ),
):
    """
    Ingest a single PDF file.

    Converts PDF to structured text, applies cleanup, and chunks for RAG.
    """
    from .ingestion.pipeline import (
        ingest_pdf,
        PipelineConfig,
        print_time_budget,
    )

    pdf = Path(pdf)
    if not pdf.exists():
        console.print(f"[red]Error: PDF not found: {pdf}[/red]")
        raise typer.Exit(1)

    cfg = load_config(config)

    pipeline_config = PipelineConfig(
        primary_converter=mode,
        ocr_engine=ocr if ocr != "none" else "tesseract",
        ocr_enabled=ocr != "none",
    )

    # Apply config overrides
    if cfg.get("ingestion"):
        ing_cfg = cfg["ingestion"]
        if "primary_converter" in ing_cfg:
            pipeline_config.primary_converter = ing_cfg["primary_converter"]
        if "ocr" in ing_cfg:
            pipeline_config.ocr_dpi = ing_cfg["ocr"].get("dpi", 220)

    # Apply pipeline settings
    if cfg.get("pipeline"):
        pipeline_config.cache_reuse = cfg["pipeline"].get("cache_reuse", False)

    console.print(f"\n[bold]Ingesting:[/bold] {pdf.name}")

    result = ingest_pdf(pdf, out, pipeline_config, force_reingest=force_reingest)

    if result.success:
        console.print(f"\n[green]Success[/green]")
        console.print(f"  Converter: {result.converter_used}")
        console.print(f"  OCR used: {result.ocr_used}")
        console.print(f"  Pages: {result.pages_processed}/{result.page_count}")
        console.print(f"  Chunks: {len(result.chunks)}")
        console.print(f"  Cache hit: {result.cache_hit}")
        console.print(f"  Time: {result.total_time:.2f}s")
    else:
        console.print(f"\n[red]Failed[/red]")
        for err in result.errors:
            console.print(f"  {err}")
        raise typer.Exit(1)


@app.command("ingest-batch")
def ingest_batch_cmd(
    pdf_dir: Path = typer.Argument(..., help="Directory containing PDFs"),
    out: Path = typer.Option(
        Path("data/outputs"),
        "--out", "-o",
        help="Output directory"
    ),
    limit: Optional[int] = typer.Option(
        None,
        "--limit", "-n",
        help="Maximum PDFs to process"
    ),
    mode: str = typer.Option(
        "auto",
        "--mode", "-m",
        help="Conversion mode"
    ),
    force_reingest: bool = typer.Option(
        False,
        "--force-reingest",
        help="Skip cache and re-process all PDFs"
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config", "-c",
        help="Path to config YAML"
    ),
):
    """
    Ingest multiple PDFs from a directory.
    """
    from .ingestion.pipeline import ingest_batch, PipelineConfig

    pdf_dir = Path(pdf_dir)
    if not pdf_dir.exists():
        console.print(f"[red]Error: Directory not found: {pdf_dir}[/red]")
        raise typer.Exit(1)

    cfg = load_config(config)

    pipeline_config = PipelineConfig(primary_converter=mode)

    # Apply pipeline settings
    if cfg.get("pipeline"):
        pipeline_config.cache_reuse = cfg["pipeline"].get("cache_reuse", False)

    results = ingest_batch(pdf_dir, out, pipeline_config, limit=limit, force_reingest=force_reingest)

    successful = sum(1 for r in results if r.success)
    cache_hits = sum(1 for r in results if r.cache_hit)
    console.print(f"\n[bold]Batch Complete[/bold]")
    console.print(f"Processed: {successful}/{len(results)} successful")
    if cache_hits:
        console.print(f"Cache hits: {cache_hits}")


@app.command("clear-cache")
def clear_cache_cmd(
    runs_dir: Path = typer.Option(
        Path("data/outputs/runs"),
        "--runs-dir",
        help="Directory containing cached runs"
    ),
    older_than_days: Optional[int] = typer.Option(
        None,
        "--older-than",
        help="Only clear runs older than N days"
    ),
    confirm: bool = typer.Option(
        False,
        "--yes", "-y",
        help="Skip confirmation prompt"
    ),
):
    """
    Clear cached ingestion runs.
    """
    from .ingestion.cache import clear_cache

    runs_dir = Path(runs_dir)

    if not runs_dir.exists():
        console.print(f"[yellow]No runs directory found: {runs_dir}[/yellow]")
        return

    # Count runs
    run_count = sum(1 for d in runs_dir.iterdir() if d.is_dir())

    if run_count == 0:
        console.print("[dim]No cached runs to clear[/dim]")
        return

    msg = f"Clear {run_count} cached runs"
    if older_than_days:
        msg += f" older than {older_than_days} days"
    msg += "?"

    if not confirm:
        if not typer.confirm(msg):
            console.print("[dim]Cancelled[/dim]")
            return

    clear_cache(str(runs_dir), older_than_days)
    console.print(f"[green]Cache cleared[/green]")


@app.command("build-index")
def build_index(
    chunks_dir: Path = typer.Argument(
        ...,
        help="Directory containing chunk JSONL files"
    ),
    out: Path = typer.Option(
        Path("data/outputs/indices"),
        "--out", "-o",
        help="Output directory for indices"
    ),
    model: str = typer.Option(
        "BAAI/bge-small-en-v1.5",
        "--model", "-m",
        help="Embedding model name"
    ),
    no_dense: bool = typer.Option(
        False,
        "--no-dense",
        help="Skip dense (FAISS) index"
    ),
    no_sparse: bool = typer.Option(
        False,
        "--no-sparse",
        help="Skip sparse (BM25) index"
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config", "-c",
        help="Path to config YAML"
    ),
):
    """
    Build retrieval indices from chunks.
    """
    from .retrieval.index_build import (
        build_indices,
        IndexConfig,
        load_chunks_from_dir,
    )

    chunks_dir = Path(chunks_dir)
    if not chunks_dir.exists():
        console.print(f"[red]Error: Chunks directory not found: {chunks_dir}[/red]")
        raise typer.Exit(1)

    cfg = load_config(config)

    # Load chunks
    console.print(f"Loading chunks from {chunks_dir}...")
    chunks = load_chunks_from_dir(chunks_dir)

    if not chunks:
        console.print("[red]Error: No chunks found[/red]")
        raise typer.Exit(1)

    console.print(f"Found {len(chunks)} chunks")

    index_config = IndexConfig(
        dense_enabled=not no_dense,
        sparse_enabled=not no_sparse,
        embedding_model=model,
    )

    result = build_indices(chunks, out, index_config)

    if result.success:
        console.print(f"\n[green]✓ Indices built successfully[/green]")
    else:
        console.print(f"\n[red]✗ Index building failed[/red]")
        for err in result.errors:
            console.print(f"  {err}")
        raise typer.Exit(1)


@app.command("eval")
def evaluate(
    questions: Path = typer.Argument(
        ...,
        help="Path to questions JSONL file"
    ),
    index_dir: Path = typer.Option(
        Path("data/outputs/indices"),
        "--index-dir", "-i",
        help="Directory containing indices"
    ),
    out: Path = typer.Option(
        Path("data/outputs/eval"),
        "--out", "-o",
        help="Output directory for results"
    ),
    k: int = typer.Option(
        10,
        "--k",
        help="Top-k for retrieval"
    ),
    mode: str = typer.Option(
        "hybrid",
        "--mode", "-m",
        help="Retrieval mode: hybrid, dense, sparse"
    ),
    rerank: bool = typer.Option(
        False,
        "--rerank/--no-rerank",
        help="Enable CrossEncoder reranking"
    ),
    rerank_model: str = typer.Option(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "--rerank-model",
        help="CrossEncoder model for reranking"
    ),
    rerank_candidates: int = typer.Option(
        80,
        "--rerank-candidates",
        help="Number of candidates to rerank"
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config", "-c",
        help="Path to config YAML"
    ),
):
    """
    Evaluate retrieval on a question set.
    """
    import time
    from .retrieval.index_build import load_indices
    from .retrieval.fusion_rrf import HybridRetriever
    from .eval.question_schema import load_questions
    from .eval.evaluate import run_evaluation, EvalConfig, ColdStartTiming

    questions_path = Path(questions)
    if not questions_path.exists():
        console.print(f"[red]Error: Questions file not found: {questions_path}[/red]")
        raise typer.Exit(1)

    # Load indices with timing
    console.print(f"Loading indices from {index_dir}...")
    index_load_start = time.perf_counter()
    faiss_index, bm25_index, chunk_lookup = load_indices(index_dir)
    index_load_ms = (time.perf_counter() - index_load_start) * 1000

    if not faiss_index and not bm25_index:
        console.print("[red]Error: No indices found[/red]")
        raise typer.Exit(1)

    console.print(f"Loaded {len(chunk_lookup)} chunks in {index_load_ms:.0f}ms")

    # Preload embedding model for dense retrieval (loaded lazily otherwise)
    embed_model_load_ms = 0.0
    if faiss_index is not None:
        console.print("[dim]Preloading embedding model...[/dim]")
        embed_load_start = time.perf_counter()
        faiss_index._load_model()  # Explicitly preload to capture timing
        embed_model_load_ms = (time.perf_counter() - embed_load_start) * 1000
        console.print(f"[dim]Embed model loaded in {embed_model_load_ms:.0f}ms[/dim]")

    # Load questions
    question_set = load_questions(questions_path)
    console.print(f"Loaded {len(question_set.questions)} questions")

    # Load config for fusion settings
    cfg = load_config(config) if config else {}
    retrieval_cfg = cfg.get("retrieval", {})
    fusion_cfg = retrieval_cfg.get("fusion", {})

    # Extract fusion settings from config
    fusion_mode = fusion_cfg.get("method", "rrf")
    score_fusion_alpha = fusion_cfg.get("score_fusion_alpha", 0.65)
    score_fusion_numeric_alpha = fusion_cfg.get("score_fusion_numeric_alpha", 0.35)
    score_fusion_query_gating = fusion_cfg.get("score_fusion_query_gating", True)

    console.print(f"[dim]Fusion mode: {fusion_mode}[/dim]")

    # Create retriever with fusion settings
    retriever = HybridRetriever(
        faiss_index,
        bm25_index,
        fusion_mode=fusion_mode,
        score_fusion_alpha=score_fusion_alpha,
        score_fusion_numeric_alpha=score_fusion_numeric_alpha,
        score_fusion_query_gating=score_fusion_query_gating,
    )

    # Preload reranker model if enabled
    rerank_model_load_ms = 0.0
    if rerank:
        from .retrieval.rerank import get_cross_encoder
        console.print("[dim]Preloading reranker model...[/dim]")
        rerank_load_start = time.perf_counter()
        get_cross_encoder(rerank_model)
        rerank_model_load_ms = (time.perf_counter() - rerank_load_start) * 1000
        console.print(f"[dim]Reranker loaded in {rerank_model_load_ms:.0f}ms[/dim]")

    cold_start = ColdStartTiming(
        index_load_time_ms=index_load_ms,
        embed_model_load_time_ms=embed_model_load_ms,
        rerank_model_load_time_ms=rerank_model_load_ms,
    )

    # Load rerank settings from config
    rerank_cfg = retrieval_cfg.get("rerank", {})
    rerank_skip_when_confident = rerank_cfg.get("skip_when_confident", True)
    rerank_skip_margin = rerank_cfg.get("skip_margin", 0.15)
    rerank_two_stage = rerank_cfg.get("two_stage", True)
    rerank_two_stage_top_n = rerank_cfg.get("two_stage_top_n", 20)
    rerank_prefer_text_rerank = rerank_cfg.get("prefer_text_rerank", True)

    # Run evaluation
    eval_config = EvalConfig(
        k_values=[1, 3, 5, k],
        retrieval_mode=mode,
        rerank=rerank,
        rerank_model=rerank_model,
        rerank_candidates=rerank_candidates,
        rerank_skip_when_confident=rerank_skip_when_confident,
        rerank_skip_margin=rerank_skip_margin,
        rerank_two_stage=rerank_two_stage,
        rerank_two_stage_top_n=rerank_two_stage_top_n,
        rerank_prefer_text_rerank=rerank_prefer_text_rerank,
    )

    result = run_evaluation(
        question_set,
        retriever,
        chunk_lookup,
        eval_config,
        out,
        cold_start=cold_start,
    )

    console.print(f"\n[green]✓ Evaluation complete[/green]")
    console.print(f"Results saved to {out}")


@app.command("ablations")
def run_ablations_cmd(
    pdf_dir: Path = typer.Argument(
        ...,
        help="Directory containing PDFs"
    ),
    questions: Path = typer.Argument(
        ...,
        help="Path to questions JSONL file"
    ),
    out: Path = typer.Option(
        Path("data/outputs/ablations"),
        "--out", "-o",
        help="Output directory for results"
    ),
    pdf_limit: Optional[int] = typer.Option(
        None,
        "--pdf-limit",
        help="Limit on PDFs to process"
    ),
    question_limit: Optional[int] = typer.Option(
        None,
        "--question-limit",
        help="Limit on questions to evaluate"
    ),
    config: Optional[Path] = typer.Option(
        None,
        "--config", "-c",
        help="Path to config YAML"
    ),
):
    """
    Run ablation studies comparing different configurations.
    """
    from .eval.ablations import run_ablations, create_default_ablations

    pdf_dir = Path(pdf_dir)
    questions_path = Path(questions)

    if not pdf_dir.exists():
        console.print(f"[red]Error: PDF directory not found: {pdf_dir}[/red]")
        raise typer.Exit(1)

    if not questions_path.exists():
        console.print(f"[red]Error: Questions file not found: {questions_path}[/red]")
        raise typer.Exit(1)

    # Load config for ablation definitions
    cfg = load_config(config)
    ablation_configs = create_default_ablations()

    results = run_ablations(
        ablation_configs,
        pdf_dir,
        questions_path,
        out,
        pdf_limit=pdf_limit,
        question_limit=question_limit,
    )

    successful = sum(1 for r in results if r.success)
    console.print(f"\n[bold]Ablations Complete[/bold]")
    console.print(f"Successful: {successful}/{len(results)}")
    console.print(f"Results saved to {out}")


@app.command("quick")
def quick_mode(
    pdf_dir: Path = typer.Option(
        Path("data/pdfs"),
        "--pdf-dir",
        help="Directory containing PDFs"
    ),
    questions: Path = typer.Option(
        Path("data/questions/questions.jsonl"),
        "--questions",
        help="Path to questions file"
    ),
    out: Path = typer.Option(
        Path("data/outputs"),
        "--out", "-o",
        help="Output directory"
    ),
    force_reingest: bool = typer.Option(
        False,
        "--force-reingest",
        help="Skip cache and re-process all PDFs"
    ),
    max_pages: int = typer.Option(
        25,
        "--max-pages",
        help="Max pages to process per PDF (0 = no limit)"
    ),
    max_seconds: int = typer.Option(
        240,
        "--max-seconds",
        help="Hard timeout per PDF in seconds (0 = no limit)"
    ),
    pdf_limit: int = typer.Option(
        3,
        "--pdf-limit", "-n",
        help="Max PDFs to process"
    ),
    max_questions: int = typer.Option(
        20,
        "--max-questions",
        help="Max questions to evaluate (0 = all). Default 20 for quick mode."
    ),
    rerank: bool = typer.Option(
        False,
        "--rerank/--no-rerank",
        help="Enable CrossEncoder reranking"
    ),
    rerank_model: str = typer.Option(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "--rerank-model",
        help="CrossEncoder model for reranking"
    ),
    rerank_candidates: int = typer.Option(
        30,
        "--rerank-candidates",
        help="Number of candidates to rerank (default 30 for quick mode)"
    ),
    retrieval_mode: str = typer.Option(
        "hybrid",
        "--retrieval-mode",
        help="Retrieval mode: dense (FAISS), sparse (BM25), hybrid (RRF fusion)"
    ),
    config: Optional[Path] = typer.Option(
        Path("configs/quick.yaml"),
        "--config", "-c",
        help="Path to config YAML"
    ),
):
    """
    Run quick mode: fast validation with caching, page caps, and timeouts.

    Default: 3 PDFs, max 25 pages each, 240s timeout, 20 questions, cache enabled.
    Target completion: 3-4 minutes.
    """
    # Validate retrieval_mode
    valid_modes = ("dense", "sparse", "hybrid")
    if retrieval_mode not in valid_modes:
        console.print(f"[red]Error: retrieval_mode must be one of {valid_modes}, got '{retrieval_mode}'[/red]")
        raise typer.Exit(1)
    from .ingestion.pipeline import ingest_batch, PipelineConfig
    from .retrieval.index_build import build_indices, IndexConfig
    from .retrieval.fusion_rrf import HybridRetriever
    from .eval.question_schema import load_questions
    from .eval.evaluate import run_evaluation, EvalConfig, ColdStartTiming
    import time

    console.print("\n[bold cyan]LocalRAG++ Quick Mode[/bold cyan]")
    console.print("=" * 50)

    # Load config
    cfg = load_config(config)

    # Build pipeline config with quick mode enabled
    pipeline_config = PipelineConfig(
        quick_mode=True,
        cache_reuse=cfg.get("pipeline", {}).get("cache_reuse", True),
        quick_max_pages_per_pdf=max_pages,
        quick_max_seconds_per_pdf=max_seconds,
    )

    # Apply ingestion settings from config
    if cfg.get("ingestion"):
        ing_cfg = cfg["ingestion"]
        pipeline_config.primary_converter = ing_cfg.get("primary_converter", "auto")
        if ing_cfg.get("docling"):
            pipeline_config.docling_enable_ocr = ing_cfg["docling"].get("enable_ocr", False)
        if ing_cfg.get("ocr"):
            pipeline_config.ocr_enabled = ing_cfg["ocr"].get("enabled", False)
            pipeline_config.ocr_engine = ing_cfg["ocr"].get("engine", "tesseract")

    console.print(f"[dim]Cache reuse: {pipeline_config.cache_reuse}[/dim]")
    console.print(f"[dim]Max pages/PDF: {pipeline_config.quick_max_pages_per_pdf}[/dim]")
    console.print(f"[dim]Max seconds/PDF: {pipeline_config.quick_max_seconds_per_pdf}[/dim]")
    console.print(f"[dim]Max questions: {max_questions if max_questions > 0 else 'all'}[/dim]")
    console.print(f"[dim]Retrieval mode: {retrieval_mode}[/dim]")
    console.print(f"[dim]Rerank: {rerank}[/dim]")
    console.print(f"[dim]Force reingest: {force_reingest}[/dim]")

    start_time = time.perf_counter()

    # Step 1: Ingest PDFs
    console.print("\n[bold]Step 1: Ingesting PDFs[/bold]")
    pdf_dir = Path(pdf_dir)

    if not pdf_dir.exists():
        console.print(f"[yellow]Warning: {pdf_dir} not found. Create it and add PDFs.[/yellow]")
        raise typer.Exit(1)

    results = ingest_batch(
        pdf_dir, out, pipeline_config,
        limit=pdf_limit,
        force_reingest=force_reingest,
    )

    # Summary of ingestion
    cache_hits = sum(1 for r in results if r.cache_hit)
    timeouts = sum(1 for r in results if r.timeout_exceeded)
    if cache_hits:
        console.print(f"[green]Cache hits: {cache_hits}/{len(results)}[/green]")
    if timeouts:
        console.print(f"[yellow]Timeouts: {timeouts}[/yellow]")

    all_chunks = []
    for r in results:
        for chunk in r.chunks:
            all_chunks.append(chunk.model_dump())

    if not all_chunks:
        console.print("[red]No chunks produced. Add PDFs to data/pdfs/[/red]")
        raise typer.Exit(1)

    console.print(f"Produced {len(all_chunks)} chunks from {len(results)} PDFs")

    # Step 2: Build indices
    console.print("\n[bold]Step 2: Building Indices[/bold]")
    index_config = IndexConfig()
    index_result = build_indices(all_chunks, out / "indices", index_config, force_rebuild=force_reingest)

    # Step 3: Generate questions if missing
    console.print("\n[bold]Step 3: Questions[/bold]")
    questions_path = Path(questions)
    chunk_lookup_path = out / "indices" / "chunk_lookup.json"

    if not questions_path.exists():
        console.print(f"[yellow]Questions not found, generating automatically...[/yellow]")

        from .eval.question_generator import generate_questions as gen_questions, GeneratorConfig
        gen_config = GeneratorConfig(arxiv_count=10, annual_report_count=25, unanswerable_count=5)
        gen_questions(chunk_lookup_path, questions_path, gen_config)
        console.print(f"[green]Generated questions saved to {questions_path}[/green]")

    # Step 4: Run evaluation
    console.print("\n[bold]Step 4: Evaluation[/bold]")
    question_set = load_questions(questions_path)
    total_questions = len(question_set.questions)

    # Limit questions for quick mode (0 = all)
    if max_questions > 0:
        question_set.questions = question_set.questions[:max_questions]

    console.print(f"Evaluating {len(question_set.questions)}/{total_questions} questions")

    chunk_lookup = {c['chunk_id']: c for c in all_chunks}
    retriever = HybridRetriever(index_result.faiss_index, index_result.bm25_index)

    # Track cold-start timing
    # FAISS build time includes embedding model load (captured by index_result)
    embed_model_load_ms = index_result.faiss_build_time * 1000 if index_result.faiss_index else 0

    # Preload reranker model if enabled to isolate its load time from first query
    rerank_model_load_ms = 0.0
    if rerank:
        from .retrieval.rerank import get_cross_encoder
        console.print("[dim]Preloading reranker model...[/dim]")
        rerank_load_start = time.perf_counter()
        get_cross_encoder(rerank_model)
        rerank_model_load_ms = (time.perf_counter() - rerank_load_start) * 1000
        console.print(f"[dim]Reranker loaded in {rerank_model_load_ms:.0f}ms[/dim]")

    cold_start = ColdStartTiming(
        index_load_time_ms=0.0,  # Built fresh, not loaded
        embed_model_load_time_ms=embed_model_load_ms,
        rerank_model_load_time_ms=rerank_model_load_ms,
    )

    eval_config = EvalConfig(
        verbose=True,
        retrieval_mode=retrieval_mode,
        rerank=rerank,
        rerank_model=rerank_model,
        rerank_candidates=rerank_candidates,
    )
    eval_result = run_evaluation(
        question_set,
        retriever,
        chunk_lookup,
        eval_config,
        out / "eval",
        cold_start=cold_start,
    )

    total_time = time.perf_counter() - start_time

    console.print("\n[bold green]Quick Mode Complete![/bold green]")
    console.print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    if cache_hits:
        console.print(f"[dim]({cache_hits} PDFs loaded from cache)[/dim]")
    console.print(f"Outputs: {out}")


@app.command("generate-questions")
def generate_questions_cmd(
    chunk_lookup: Path = typer.Option(
        Path("data/outputs/indices/chunk_lookup.json"),
        "--chunk-lookup", "-c",
        help="Path to chunk_lookup.json"
    ),
    out: Path = typer.Option(
        Path("data/questions/questions.jsonl"),
        "--out", "-o",
        help="Output path for questions.jsonl"
    ),
    arxiv_count: int = typer.Option(30, "--arxiv", help="Questions for arXiv PDFs"),
    annual_count: int = typer.Option(70, "--annual", help="Questions for Annual Report PDFs"),
    unanswerable_count: int = typer.Option(20, "--unanswerable", help="Unanswerable questions"),
    seed: int = typer.Option(42, "--seed", help="Random seed for reproducibility"),
):
    """
    Generate evaluation questions from extracted chunks (no LLM required).

    Creates deterministic questions using heuristic patterns:
    - Section-based questions from headings
    - Definition questions from 'X is/means Y' patterns
    - Numeric questions from financial data
    - Table questions from structured data
    - Unanswerable questions for rejection testing
    """
    import time
    from .eval.question_generator import (
        generate_questions,
        GeneratorConfig,
        print_generation_summary,
    )

    chunk_lookup = Path(chunk_lookup)
    out = Path(out)

    if not chunk_lookup.exists():
        console.print(f"[red]Error: Chunk lookup not found: {chunk_lookup}[/red]")
        console.print("Run ingestion and build-index first.")
        raise typer.Exit(1)

    # Estimate time (very fast, ~5-10 seconds)
    console.print("\n[bold]Question Generation[/bold]")
    console.print(f"Chunk lookup: {chunk_lookup}")
    console.print(f"Output: {out}")
    console.print(f"Estimated time: 5-15 seconds")
    console.print()

    config = GeneratorConfig(
        seed=seed,
        arxiv_count=arxiv_count,
        annual_report_count=annual_count,
        unanswerable_count=unanswerable_count,
    )

    start_time = time.perf_counter()

    questions = generate_questions(chunk_lookup, out, config)

    duration = time.perf_counter() - start_time

    print_generation_summary(questions)

    console.print(f"\n[green]Generated {len(questions.questions)} questions in {duration:.1f}s[/green]")
    console.print(f"Saved to: {out}")


@app.command("analyze-quality")
def analyze_quality_cmd(
    pdf_dir: Path = typer.Option(
        Path("data/pdfs"),
        "--pdf-dir",
        help="Directory containing PDFs"
    ),
    out: Path = typer.Option(
        Path("data/outputs/doc_quality"),
        "--out", "-o",
        help="Output directory for quality artifacts"
    ),
    max_pages: int = typer.Option(
        0,
        "--max-pages",
        help="Max pages per PDF to analyze (0 = all)"
    ),
    pdf_limit: int = typer.Option(
        0,
        "--pdf-limit", "-n",
        help="Max number of PDFs to analyze (0 = all)"
    ),
    eval_dir: Optional[Path] = typer.Option(
        None,
        "--eval-dir",
        help="Evaluation results directory for correlation analysis"
    ),
):
    """
    Analyze document quality across a PDF corpus.

    Computes page-level and document-level text quality features using
    lightweight deterministic heuristics. Classifies pages and documents
    by extractability quality (digital_clean, digital_noisy, low_text,
    likely_scanned, mixed_or_uncertain). Generates paper-ready artifacts.
    """
    import time
    from .ingestion.doc_quality import (
        analyze_corpus_quality,
        write_quality_outputs,
    )

    pdf_dir = Path(pdf_dir)
    if not pdf_dir.exists():
        console.print(f"[red]Error: PDF directory not found: {pdf_dir}[/red]")
        raise typer.Exit(1)

    console.print("\n[bold cyan]LocalRAG++ Document Quality Analysis[/bold cyan]")
    console.print("=" * 50)

    mp = max_pages if max_pages > 0 else None
    pl = pdf_limit if pdf_limit > 0 else None

    start = time.perf_counter()

    console.print(f"[dim]PDF directory: {pdf_dir}[/dim]")
    console.print(f"[dim]Max pages/PDF: {mp or 'all'}[/dim]")
    console.print(f"[dim]PDF limit: {pl or 'all'}[/dim]")

    all_pages, all_docs = analyze_corpus_quality(pdf_dir, max_pages_per_pdf=mp, pdf_limit=pl)

    console.print(f"\nAnalyzed {len(all_pages)} pages across {len(all_docs)} documents")

    # Write outputs
    paths = write_quality_outputs(all_pages, all_docs, out)

    # Generate paper artifacts via analysis script
    try:
        from scripts.analyze_doc_quality import (
            generate_page_class_distribution,
            generate_document_quality_summary,
            generate_quality_distribution_plot,
            correlate_with_eval,
        )
        generate_page_class_distribution(all_pages, out)
        generate_document_quality_summary(all_docs, out)
        generate_quality_distribution_plot(all_docs, out)

        eval_path = eval_dir or Path("data/outputs/eval")
        if eval_path.exists():
            correlate_with_eval(all_docs, eval_path, None, out)
    except ImportError:
        console.print("[dim]Analysis script not available, skipping paper artifacts[/dim]")

    elapsed = time.perf_counter() - start
    console.print(f"\n[bold green]Quality analysis complete in {elapsed:.1f}s[/bold green]")
    console.print(f"Outputs: {out}")

    # Print summary table
    from rich.table import Table as RichTable
    table = RichTable(title="Document Quality Summary")
    table.add_column("Document", style="cyan")
    table.add_column("Class", style="green")
    table.add_column("Score", justify="right")
    table.add_column("Pages", justify="right")
    table.add_column("Clean", justify="right")
    table.add_column("Noisy", justify="right")
    table.add_column("Low", justify="right")

    for ds in all_docs:
        table.add_row(
            ds.document_id[:30],
            ds.dominant_document_quality_class,
            f"{ds.mean_page_quality_score:.3f}",
            str(ds.pages_analyzed),
            str(ds.digital_clean_pages),
            str(ds.digital_noisy_pages),
            str(ds.low_text_pages),
        )
    console.print(table)


@app.command("info")
def info():
    """
    Show system information and dependency status.
    """
    table = Table(title="LocalRAG++ System Info")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Notes")

    # Python version
    import platform
    table.add_row("Python", platform.python_version(), "")

    # Check dependencies
    deps = [
        ("typer", "CLI framework"),
        ("rich", "Terminal formatting"),
        ("loguru", "Logging"),
        ("pydantic", "Data validation"),
        ("pymupdf", "PDF processing"),
        ("sentence_transformers", "Embeddings"),
        ("faiss", "Dense retrieval"),
        ("rank_bm25", "Sparse retrieval"),
        ("pytesseract", "OCR (Tesseract)"),
    ]

    for dep, desc in deps:
        try:
            __import__(dep.replace("-", "_"))
            table.add_row(dep, "✓ Installed", desc)
        except ImportError:
            table.add_row(dep, "✗ Missing", desc)

    # Optional deps
    optional = [
        ("docling", "Advanced PDF parsing"),
        ("marker", "Math-heavy PDFs"),
        ("paddleocr", "Alternative OCR"),
    ]

    table.add_row("─" * 20, "─" * 12, "─" * 25)
    table.add_row("[dim]Optional[/dim]", "", "")

    for dep, desc in optional:
        try:
            __import__(dep)
            table.add_row(dep, "✓ Installed", desc)
        except ImportError:
            table.add_row(dep, "○ Not installed", desc)

    console.print(table)

    # Check Tesseract
    console.print("\n[bold]External Tools:[/bold]")
    try:
        import pytesseract
        version = pytesseract.get_tesseract_version()
        console.print(f"  Tesseract: [green]✓[/green] {version}")
    except Exception as e:
        console.print(f"  Tesseract: [red]✗ Not found[/red] ({e})")

    # Check Poppler (pdftoppm)
    pdftoppm_path = shutil.which("pdftoppm")
    if pdftoppm_path:
        try:
            out = subprocess.check_output(
                ["pdftoppm", "-v"], stderr=subprocess.STDOUT, text=True, timeout=5
            )
            ver_line = out.splitlines()[0].strip() if out else "pdftoppm found"
            console.print(f"  Poppler: [green]✓[/green] {ver_line}")
        except Exception:
            console.print("  Poppler: [green]✓[/green] pdftoppm found (version check failed)")
    else:
        console.print("  Poppler: [red]✗ Not found[/red] (pdftoppm not in PATH. Needed for pdf2image OCR.)")


def main():
    """Entry point for the CLI."""
    app()


if __name__ == "__main__":
    main()
