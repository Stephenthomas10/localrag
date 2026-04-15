"""Main evaluation harness for RAG system."""

import json
import time
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field, asdict
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn

from .question_schema import Question, QuestionSet, load_questions
from .metrics import (
    compute_precision_at_k,
    compute_recall_at_k,
    compute_evidence_hit,
    compute_mrr,
    get_relevant_chunk_ids,
    aggregate_metrics,
    AggregatedMetrics,
)
from .latency import LatencyTracker


console = Console()


@dataclass
class EvalConfig:
    """Configuration for evaluation.

    Note: This is a retrieval-only evaluation mode. It does NOT generate answers
    using an LLM. Metrics reported are purely retrieval and evidence quality metrics.
    """
    k_values: list[int] = field(default_factory=lambda: [1, 3, 5, 10])
    compute_groundedness: bool = True
    retrieval_mode: str = "hybrid"  # hybrid, dense, sparse
    save_per_question: bool = True
    verbose: bool = True
    # Evaluation mode indicator (for output clarity)
    eval_mode: str = "retrieval"  # "retrieval" = retrieval-only, no LLM answer generation
    # CrossEncoder reranking options
    rerank: bool = False
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 80
    rerank_batch_size: int = 16
    rerank_max_chars: int = 512
    # Phase 1: Conditional reranking options
    rerank_skip_when_confident: bool = True  # Skip rerank when retrieval is confident
    rerank_skip_margin: float = 0.15  # Margin threshold for skip decision
    rerank_two_stage: bool = True  # Use two-stage reranking
    rerank_two_stage_top_n: int = 20  # Candidates for second stage
    rerank_prefer_text_rerank: bool = True  # Use text_rerank field if available


@dataclass
class QuestionResult:
    """Evaluation result for a single question."""
    qid: str
    question: str
    retrieved_ids: list[str]
    retrieved_texts: list[str]
    metrics: dict = field(default_factory=dict)
    # Per-question timing (milliseconds)
    retrieval_time_ms: float = 0.0
    rerank_time_ms: float = 0.0
    total_time_ms: float = 0.0


@dataclass
class ColdStartTiming:
    """Cold-start timing measurements (milliseconds)."""
    index_load_time_ms: float = 0.0
    embed_model_load_time_ms: float = 0.0
    rerank_model_load_time_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.index_load_time_ms + self.embed_model_load_time_ms + self.rerank_model_load_time_ms


@dataclass
class EvalResult:
    """Complete evaluation result."""
    config: EvalConfig
    aggregated: Optional[AggregatedMetrics] = None
    per_question: list[QuestionResult] = field(default_factory=list)
    total_time: float = 0.0
    latency_stats: dict = field(default_factory=dict)
    # Cold-start timing (passed in from caller)
    cold_start: ColdStartTiming = field(default_factory=ColdStartTiming)
    # Run-level timing (milliseconds) - set by run_evaluation
    eval_loop_time_ms: float = 0.0
    # Legacy fields (seconds) - kept for backwards compatibility
    init_time_s: float = 0.0
    eval_time_s: float = 0.0


def run_evaluation(
    questions: QuestionSet,
    retriever,  # HybridRetriever or similar
    chunk_lookup: dict[str, dict],
    config: Optional[EvalConfig] = None,
    output_dir: Optional[Path] = None,
    cold_start: Optional[ColdStartTiming] = None,
) -> EvalResult:
    """
    Run evaluation on a set of questions.

    Args:
        questions: QuestionSet to evaluate
        retriever: Retriever with search() method
        chunk_lookup: Dict mapping chunk_id to chunk data
        config: Evaluation configuration
        output_dir: Optional directory to save results
        cold_start: Optional cold-start timing (index/model load times)

    Returns:
        EvalResult with all metrics
    """
    if config is None:
        config = EvalConfig()
    if cold_start is None:
        cold_start = ColdStartTiming()

    # Log rerank configuration
    if config.rerank:
        logger.info(
            f"Rerank: enabled, model={config.rerank_model}, "
            f"candidates={config.rerank_candidates}, batch_size={config.rerank_batch_size}, "
            f"max_chars={config.rerank_max_chars}"
        )
    else:
        logger.debug("Rerank: disabled")

    result = EvalResult(config=config, cold_start=cold_start)
    latency_tracker = LatencyTracker()
    start_time = time.perf_counter()
    eval_loop_start = time.perf_counter()

    per_question_metrics = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        console=console,
        disable=not config.verbose,
    ) as progress:
        task = progress.add_task("Evaluating...", total=len(questions.questions))

        for question in questions.questions:
            q_result = _evaluate_question(
                question,
                retriever,
                chunk_lookup,
                config,
                latency_tracker,
            )
            result.per_question.append(q_result)
            per_question_metrics.append(q_result.metrics)

            progress.advance(task)

    # Compute eval loop time
    eval_loop_end = time.perf_counter()
    result.eval_loop_time_ms = (eval_loop_end - eval_loop_start) * 1000

    # Aggregate metrics
    result.aggregated = aggregate_metrics(per_question_metrics, config.k_values)
    result.total_time = time.perf_counter() - start_time

    # Build latency stats including per-question total
    stats = latency_tracker.get_stats()
    result.latency_stats = {
        op: asdict(s)
        for op, s in stats.items()
    }

    # Add per-question total_time stats
    total_times = [q.total_time_ms for q in result.per_question if q.total_time_ms > 0]
    if total_times:
        from statistics import mean, median, stdev
        sorted_times = sorted(total_times)
        n = len(sorted_times)
        result.latency_stats["per_question_total"] = {
            "operation": "per_question_total",
            "count": n,
            "mean_ms": mean(total_times),
            "median_ms": median(total_times),
            "std_ms": stdev(total_times) if n > 1 else 0.0,
            "min_ms": min(total_times),
            "max_ms": max(total_times),
            "p95_ms": sorted_times[int(n * 0.95)] if n > 1 else sorted_times[-1],
            "p99_ms": sorted_times[int(n * 0.99)] if n > 1 else sorted_times[-1],
        }

    # Set legacy timing fields (seconds) for backwards compatibility
    result.init_time_s = result.cold_start.total_ms / 1000
    result.eval_time_s = result.eval_loop_time_ms / 1000

    # Log timing summary
    retrieval_total = stats.get("retrieval")
    rerank_total = stats.get("rerank")
    retrieval_s = (retrieval_total.mean_ms * retrieval_total.count / 1000) if retrieval_total else 0
    rerank_s = (rerank_total.mean_ms * rerank_total.count / 1000) if rerank_total else 0
    cold_s = result.cold_start.total_ms / 1000
    logger.info(
        f"Timing: cold_start={cold_s:.1f}s, retrieval={retrieval_s:.1f}s, rerank={rerank_s:.1f}s, "
        f"eval_loop={result.eval_time_s:.1f}s, total={result.total_time:.1f}s"
    )

    # Print summary
    if config.verbose:
        _print_eval_summary(result)

    # Save results
    if output_dir:
        _save_eval_results(result, output_dir, latency_tracker)

    return result


def _evaluate_question(
    question: Question,
    retriever,
    chunk_lookup: dict[str, dict],
    config: EvalConfig,
    latency_tracker: LatencyTracker,
    reranker_scorer=None,  # Optional custom scorer for testing
) -> QuestionResult:
    """Evaluate a single question.

    This is retrieval-only evaluation. Metrics reported:
    - precision@k, recall@k: standard retrieval metrics
    - mrr: mean reciprocal rank
    - groundedness: fraction of answer key phrases found in retrieved context

    Note: No LLM answer generation is performed. This is purely retrieval evaluation.
    """
    question_start = time.perf_counter()

    q_result = QuestionResult(
        qid=question.qid,
        question=question.question,
        retrieved_ids=[],
        retrieved_texts=[],
    )

    # Determine how many candidates to fetch
    final_top_k = max(config.k_values)
    fetch_k = max(final_top_k, config.rerank_candidates) if config.rerank else final_top_k

    # Run retrieval with timing
    retrieval_start = time.perf_counter()
    with latency_tracker.track("retrieval", {"qid": question.qid}):
        try:
            search_results = retriever.search(
                question.question,
                top_k=fetch_k,
                mode=config.retrieval_mode,
            )
        except Exception as e:
            logger.warning(f"Retrieval failed for {question.qid}: {e}")
            search_results = []
    retrieval_end = time.perf_counter()
    q_result.retrieval_time_ms = (retrieval_end - retrieval_start) * 1000

    # Apply CrossEncoder reranking if enabled
    rerank_time_ms = 0.0
    rerank_skipped = False

    if config.rerank and search_results:
        from ..retrieval.rerank import (
            cross_encoder_rerank,
            check_should_rerank,
            two_stage_rerank,
            ConditionalRerankConfig,
        )

        # Phase 1: Check if we should skip reranking (conditional rerank)
        should_rerank = True
        if config.rerank_skip_when_confident:
            # Get raw dense and sparse results for confidence check
            try:
                dense_results, sparse_results = retriever.get_raw_results(
                    question.question, top_k=fetch_k
                )
                rerank_config = ConditionalRerankConfig(
                    skip_when_top1_agrees=True,
                    skip_margin_threshold=config.rerank_skip_margin,
                )
                decision = check_should_rerank(dense_results, sparse_results, rerank_config)
                should_rerank = decision.should_rerank

                if not should_rerank:
                    logger.debug(f"Skipping rerank for {question.qid}: {decision.reason}")
                    rerank_skipped = True
                    latency_tracker.record("rerank_skipped", 0.0, {"qid": question.qid})
            except Exception as e:
                # If confidence check fails, proceed with reranking
                logger.debug(f"Confidence check failed, proceeding with rerank: {e}")

        if should_rerank:
            # Convert to candidate format for reranker
            candidates = [
                {
                    'chunk_id': r.chunk_id,
                    'text': chunk_lookup.get(r.chunk_id, {}).get('text', ''),
                    'text_rerank': chunk_lookup.get(r.chunk_id, {}).get('text_rerank'),
                    'score': getattr(r, 'rrf_score', getattr(r, 'score', 0.0)),
                    'rank': getattr(r, 'final_rank', getattr(r, 'rank', i + 1)),
                }
                for i, r in enumerate(search_results[:config.rerank_candidates])
            ]

            rerank_start = time.perf_counter()
            with latency_tracker.track("rerank", {"qid": question.qid}):
                # Phase 1: Use two-stage reranking if enabled
                if config.rerank_two_stage:
                    rerank_config = ConditionalRerankConfig(
                        two_stage_enabled=True,
                        two_stage_top_n=config.rerank_two_stage_top_n,
                        prefer_text_rerank=config.rerank_prefer_text_rerank,
                    )
                    reranked, _ = two_stage_rerank(
                        query=question.question,
                        candidates=candidates,
                        chunk_lookup=chunk_lookup,
                        config=rerank_config,
                        top_k=final_top_k,
                        model_name=config.rerank_model,
                        scorer=reranker_scorer,
                        batch_size=config.rerank_batch_size,
                        max_chars=config.rerank_max_chars,
                    )
                else:
                    reranked = cross_encoder_rerank(
                        query=question.question,
                        candidates=candidates,
                        top_k=final_top_k,
                        model_name=config.rerank_model,
                        scorer=reranker_scorer,
                        batch_size=config.rerank_batch_size,
                        max_chars=config.rerank_max_chars,
                        prefer_text_rerank=config.rerank_prefer_text_rerank,
                    )
            rerank_end = time.perf_counter()
            rerank_time_ms = (rerank_end - rerank_start) * 1000

            q_result.retrieved_ids = [r.chunk_id for r in reranked]
            q_result.retrieved_texts = [r.text for r in reranked]
        else:
            # Rerank skipped - use retrieval results directly
            q_result.retrieved_ids = [r.chunk_id for r in search_results[:final_top_k]]
            q_result.retrieved_texts = [
                chunk_lookup.get(r.chunk_id, {}).get('text', '')
                for r in search_results[:final_top_k]
            ]
    else:
        q_result.retrieved_ids = [r.chunk_id for r in search_results[:final_top_k]]
        q_result.retrieved_texts = [
            chunk_lookup.get(r.chunk_id, {}).get('text', '')
            for r in search_results[:final_top_k]
        ]

    q_result.rerank_time_ms = rerank_time_ms

    # Get relevant chunk IDs from evidence
    relevant_ids = get_relevant_chunk_ids(question, chunk_lookup)

    # Compute retrieval metrics
    for k in config.k_values:
        prec = compute_precision_at_k(q_result.retrieved_ids, relevant_ids, k)
        rec = compute_recall_at_k(q_result.retrieved_ids, relevant_ids, k)

        q_result.metrics[prec.name] = prec.value
        q_result.metrics[rec.name] = rec.value

    # MRR
    mrr = compute_mrr(q_result.retrieved_ids, relevant_ids)
    q_result.metrics['mrr'] = mrr.value

    # Evidence hit: binary retrieval-hit metric (1.0 if any gold chunk in top-k, else 0.0)
    # Uses same gold_ids as precision/recall for consistency
    if config.compute_groundedness:
        k_eval = max(config.k_values)
        evidence_hit = compute_evidence_hit(
            q_result.retrieved_ids,
            relevant_ids,
            k=k_eval,
        )
        q_result.metrics[evidence_hit.name] = evidence_hit.value

    # Total time for this question
    question_end = time.perf_counter()
    q_result.total_time_ms = (question_end - question_start) * 1000

    return q_result


def _print_eval_summary(result: EvalResult):
    """Print evaluation summary table.

    Note: This is retrieval-only evaluation. Metrics are purely retrieval quality.
    """
    if not result.aggregated:
        return

    agg = result.aggregated
    config = result.config

    # Build title with mode indicator
    mode_str = f"[{config.eval_mode}]"
    if config.rerank:
        mode_str += " +rerank"
    table = Table(title=f"Evaluation Results {mode_str}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    # Retrieval metrics
    for k in sorted(agg.precision_at_k.keys()):
        table.add_row(f"Precision@{k}", f"{agg.precision_at_k[k]:.3f}")

    for k in sorted(agg.recall_at_k.keys()):
        table.add_row(f"Recall@{k}", f"{agg.recall_at_k[k]:.3f}")

    table.add_row("MRR", f"{agg.mrr:.3f}")
    table.add_row("─" * 15, "─" * 10)

    # Evidence quality metrics
    table.add_row("Evidence Hit@10", f"{agg.evidence_hit_at_10:.3f}")

    table.add_row("─" * 15, "─" * 10)
    table.add_row("Total Questions", str(agg.total_questions))

    # Timing breakdown
    table.add_row("─" * 15, "─" * 10)
    cold_start_ms = result.cold_start.total_ms
    if cold_start_ms > 0:
        table.add_row("Cold Start", f"{cold_start_ms:.0f}ms")
        if result.cold_start.index_load_time_ms > 0:
            table.add_row("  Index Load", f"{result.cold_start.index_load_time_ms:.0f}ms")
        if result.cold_start.embed_model_load_time_ms > 0:
            table.add_row("  Embed Model", f"{result.cold_start.embed_model_load_time_ms:.0f}ms")
        if result.cold_start.rerank_model_load_time_ms > 0:
            table.add_row("  Rerank Model", f"{result.cold_start.rerank_model_load_time_ms:.0f}ms")
    table.add_row("Eval Loop", f"{result.eval_loop_time_ms:.0f}ms")
    # Total = cold_start + eval_loop (invariant)
    total_time_ms = result.cold_start.total_ms + result.eval_loop_time_ms
    table.add_row("Total Time", f"{total_time_ms / 1000:.2f}s")

    # Warm latency summary (per-question)
    if result.latency_stats:
        pq_stats = result.latency_stats.get("per_question_total", {})
        if pq_stats:
            table.add_row("─" * 15, "─" * 10)
            table.add_row("Warm Latency (per-q)", "")
            table.add_row("  Mean", f"{pq_stats.get('mean_ms', 0):.1f}ms")
            table.add_row("  P50", f"{pq_stats.get('median_ms', 0):.1f}ms")
            table.add_row("  P95", f"{pq_stats.get('p95_ms', 0):.1f}ms")
            table.add_row("  P99", f"{pq_stats.get('p99_ms', 0):.1f}ms")

    console.print(table)


def _save_eval_results(
    result: EvalResult,
    output_dir: Path,
    latency_tracker: LatencyTracker,
):
    """Save evaluation results to files.

    Outputs:
    - metrics.json: Aggregated metrics with run metadata
    - per_q_results.jsonl: Per-question results with timing
    - latency.csv: Detailed latency breakdown
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = result.config

    # Save aggregated metrics with run metadata
    metrics_path = output_dir / "metrics.json"
    cold_start = result.cold_start

    # Timing invariant: total = cold_start + eval_loop
    total_time_ms = cold_start.total_ms + result.eval_loop_time_ms

    metrics_data = {
        # Run metadata (for reproducibility / paper clarity)
        "eval_mode": config.eval_mode,
        "retrieval_mode": config.retrieval_mode,
        "rerank_enabled": config.rerank,
        "rerank_model": config.rerank_model if config.rerank else None,
        "rerank_candidates": config.rerank_candidates if config.rerank else None,
        "k_values": config.k_values,
        # Retrieval metrics
        "precision_at_k": result.aggregated.precision_at_k if result.aggregated else {},
        "recall_at_k": result.aggregated.recall_at_k if result.aggregated else {},
        "mrr": result.aggregated.mrr if result.aggregated else 0,
        # Evidence quality metric (renamed from groundedness)
        "evidence_hit@10": result.aggregated.evidence_hit_at_10 if result.aggregated else 0,
        # Counts
        "total_questions": result.aggregated.total_questions if result.aggregated else 0,
        # Cold-start timing (milliseconds)
        "index_load_time_ms": cold_start.index_load_time_ms,
        "embed_model_load_time_ms": cold_start.embed_model_load_time_ms,
        "rerank_model_load_time_ms": cold_start.rerank_model_load_time_ms,
        "cold_start_total_time_ms": cold_start.total_ms,
        # Eval loop timing (milliseconds)
        "eval_loop_time_ms": result.eval_loop_time_ms,
        # Total timing (milliseconds) - INVARIANT: cold_start + eval_loop
        "total_time_ms": total_time_ms,
        # Legacy timing fields (seconds) - backwards compatibility
        # total_time_s derived from total_time_ms for consistency
        "total_time_s": total_time_ms / 1000,
        "init_time_s": cold_start.total_ms / 1000,
        "eval_time_s": result.eval_loop_time_ms / 1000,
        # Latency stats (milliseconds)
        "latency_stats": result.latency_stats,
    }

    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_data, f, indent=2)
    logger.info(f"Saved metrics to {metrics_path}")

    # Save per-question results with full timing
    if config.save_per_question:
        per_q_path = output_dir / "per_q_results.jsonl"
        with open(per_q_path, 'w', encoding='utf-8') as f:
            for q_result in result.per_question:
                data = {
                    # Run metadata (for each line, enables filtering)
                    "eval_mode": config.eval_mode,
                    "retrieval_mode": config.retrieval_mode,
                    "rerank_enabled": config.rerank,
                    # Question data
                    "qid": q_result.qid,
                    "question": q_result.question,
                    "retrieved_ids": q_result.retrieved_ids,
                    "metrics": q_result.metrics,
                    # Timing (milliseconds)
                    "retrieval_time_ms": q_result.retrieval_time_ms,
                    "rerank_time_ms": q_result.rerank_time_ms,
                    "total_time_ms": q_result.total_time_ms,
                }
                f.write(json.dumps(data) + '\n')
        logger.info(f"Saved per-question results to {per_q_path}")

    # Save latency
    latency_tracker.save_stats_csv(output_dir / "latency.csv")


def estimate_eval_time(
    num_questions: int,
    retrieval_time_per_query: float = 0.1,
) -> float:
    """Estimate evaluation time in seconds."""
    # Retrieval + metric computation
    return num_questions * (retrieval_time_per_query + 0.01)
