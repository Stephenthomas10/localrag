"""Evaluation metrics for RAG systems."""

import re
from typing import Optional
from collections import Counter
from dataclasses import dataclass
from loguru import logger


@dataclass
class MetricResult:
    """Result of computing a metric."""
    name: str
    value: float
    details: dict = None

    def __post_init__(self):
        if self.details is None:
            self.details = {}


def normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = re.sub(r'[^\w\s]', ' ', text)
    # Normalize whitespace
    text = ' '.join(text.split())
    return text


def tokenize(text: str) -> list[str]:
    """Simple word tokenization."""
    return normalize_text(text).split()


def compute_exact_match(
    prediction: str,
    gold: str,
) -> MetricResult:
    """
    Compute exact match score.

    Returns 1.0 if normalized prediction exactly matches gold, else 0.0.
    """
    pred_norm = normalize_text(prediction)
    gold_norm = normalize_text(gold)

    match = pred_norm == gold_norm
    return MetricResult(
        name="exact_match",
        value=1.0 if match else 0.0,
        details={
            "prediction_normalized": pred_norm[:100],
            "gold_normalized": gold_norm[:100],
        }
    )


def compute_token_f1(
    prediction: str,
    gold: str,
) -> MetricResult:
    """
    Compute token-level F1 score.

    Measures overlap between prediction and gold tokens.
    """
    pred_tokens = tokenize(prediction)
    gold_tokens = tokenize(gold)

    if not gold_tokens:
        # Empty gold: if prediction is also empty, perfect; else 0
        f1 = 1.0 if not pred_tokens else 0.0
        return MetricResult(name="token_f1", value=f1)

    if not pred_tokens:
        return MetricResult(name="token_f1", value=0.0)

    # Count token occurrences
    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)

    # Compute overlap
    overlap = sum((pred_counter & gold_counter).values())

    precision = overlap / len(pred_tokens) if pred_tokens else 0
    recall = overlap / len(gold_tokens) if gold_tokens else 0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return MetricResult(
        name="token_f1",
        value=f1,
        details={
            "precision": precision,
            "recall": recall,
            "overlap_tokens": overlap,
            "pred_tokens": len(pred_tokens),
            "gold_tokens": len(gold_tokens),
        }
    )


def compute_precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> MetricResult:
    """
    Compute Precision@k.

    Precision@k = |relevant in top-k| / k
    """
    top_k = retrieved_ids[:k]
    relevant_in_k = sum(1 for doc_id in top_k if doc_id in relevant_ids)

    precision = relevant_in_k / k if k > 0 else 0.0

    return MetricResult(
        name=f"precision@{k}",
        value=precision,
        details={
            "relevant_in_k": relevant_in_k,
            "k": k,
        }
    )


def compute_recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> MetricResult:
    """
    Compute Recall@k.

    Recall@k = |relevant in top-k| / |total relevant|
    """
    if not relevant_ids:
        return MetricResult(
            name=f"recall@{k}",
            value=1.0,  # No relevant docs means perfect recall
            details={"relevant_in_k": 0, "total_relevant": 0, "k": k}
        )

    top_k = retrieved_ids[:k]
    relevant_in_k = sum(1 for doc_id in top_k if doc_id in relevant_ids)

    recall = relevant_in_k / len(relevant_ids)

    return MetricResult(
        name=f"recall@{k}",
        value=recall,
        details={
            "relevant_in_k": relevant_in_k,
            "total_relevant": len(relevant_ids),
            "k": k,
        }
    )


def compute_evidence_hit(
    retrieved_ids: list[str],
    gold_ids: set[str],
    k: int,
) -> MetricResult:
    """
    Compute evidence_hit@k score (binary retrieval-hit metric).

    DEFINITION (submission-safe, retrieval-only mode):
    evidence_hit@k = 1.0 if ANY gold support chunk appears in retrieved_ids[:k], else 0.0.

    This aligns with precision/recall by using the same gold_ids (from question.evidence).
    For aggregation, mean(per_q_evidence_hit) gives the fraction of questions where
    at least one gold chunk was retrieved in the top-k.

    Args:
        retrieved_ids: List of retrieved chunk IDs (ordered by rank)
        gold_ids: Set of gold/relevant chunk IDs (same as used for precision/recall)
        k: Evaluation depth (use max(k_values) for alignment with retrieval eval)

    Returns:
        MetricResult with evidence_hit@k score (1.0 or 0.0)
    """
    if not gold_ids:
        # No gold evidence: consider hit by default (nothing to miss)
        return MetricResult(
            name=f"evidence_hit@{k}",
            value=1.0,
            details={"reason": "no gold_ids", "k": k}
        )

    top_k = retrieved_ids[:k]
    hit = any(rid in gold_ids for rid in top_k)

    return MetricResult(
        name=f"evidence_hit@{k}",
        value=1.0 if hit else 0.0,
        details={
            "hit": hit,
            "k": k,
            "gold_count": len(gold_ids),
            "retrieved_count": len(top_k),
        }
    )


# Backwards compatibility alias
def compute_groundedness(
    retrieved_ids: list[str],
    gold_ids: set[str],
    k: int,
) -> MetricResult:
    """Deprecated: Use compute_evidence_hit instead."""
    result = compute_evidence_hit(retrieved_ids, gold_ids, k)
    # Return with legacy name for backwards compatibility
    return MetricResult(
        name="groundedness",
        value=result.value,
        details=result.details,
    )


def compute_mrr(
    retrieved_ids: list[str],
    relevant_ids: set[str],
) -> MetricResult:
    """
    Compute Mean Reciprocal Rank.

    MRR = 1 / rank of first relevant document
    """
    for rank, doc_id in enumerate(retrieved_ids, 1):
        if doc_id in relevant_ids:
            return MetricResult(
                name="mrr",
                value=1.0 / rank,
                details={"first_relevant_rank": rank}
            )

    return MetricResult(
        name="mrr",
        value=0.0,
        details={"first_relevant_rank": None}
    )


def get_relevant_chunk_ids(
    question,  # Question object
    chunk_lookup: dict,
    match_by_page: bool = True,
) -> set[str]:
    """
    Get relevant chunk IDs for a question based on evidence.

    If evidence specifies page numbers, matches chunks whose page_span
    overlaps with the evidence page.
    """
    relevant = set()

    for evidence in question.evidence:
        target_pdf = evidence.pdf

        for chunk_id, chunk in chunk_lookup.items():
            # Check PDF match
            if chunk.get('source_pdf', '') != target_pdf:
                continue

            # Check page match if evidence has page
            if evidence.page is not None and match_by_page:
                chunk_pages = chunk.get('page_span', [])
                if chunk_pages and evidence.page in chunk_pages:
                    relevant.add(chunk_id)
                elif not chunk_pages:
                    # No page info, consider it potentially relevant
                    relevant.add(chunk_id)
            else:
                # No page specified, consider all chunks from that PDF
                relevant.add(chunk_id)

            # Check span match if evidence has span
            if evidence.span:
                chunk_text = chunk.get('text', '').lower()
                if evidence.span.lower() in chunk_text:
                    relevant.add(chunk_id)

    return relevant


@dataclass
class AggregatedMetrics:
    """Aggregated metrics across all questions."""
    precision_at_k: dict[int, float]  # k -> avg precision
    recall_at_k: dict[int, float]  # k -> avg recall
    exact_match: float
    token_f1: float
    evidence_hit_at_10: float  # Binary: 1.0 if any gold chunk in top-10
    mrr: float
    total_questions: int

    # Backwards compatibility property
    @property
    def groundedness(self) -> float:
        """Deprecated: Use evidence_hit_at_10 instead."""
        return self.evidence_hit_at_10


def aggregate_metrics(
    per_question_metrics: list[dict],
    k_values: list[int] = [1, 3, 5, 10],
) -> AggregatedMetrics:
    """
    Aggregate per-question metrics into summary statistics.
    """
    n = len(per_question_metrics)
    max_k = max(k_values) if k_values else 10
    evidence_hit_key = f"evidence_hit@{max_k}"

    if n == 0:
        return AggregatedMetrics(
            precision_at_k={k: 0.0 for k in k_values},
            recall_at_k={k: 0.0 for k in k_values},
            exact_match=0.0,
            token_f1=0.0,
            evidence_hit_at_10=0.0,
            mrr=0.0,
            total_questions=0,
        )

    # Aggregate each metric
    precision_at_k = {}
    recall_at_k = {}

    for k in k_values:
        prec_key = f"precision@{k}"
        rec_key = f"recall@{k}"

        prec_values = [m.get(prec_key, 0.0) for m in per_question_metrics]
        rec_values = [m.get(rec_key, 0.0) for m in per_question_metrics]

        precision_at_k[k] = sum(prec_values) / n
        recall_at_k[k] = sum(rec_values) / n

    em_values = [m.get('exact_match', 0.0) for m in per_question_metrics]
    f1_values = [m.get('token_f1', 0.0) for m in per_question_metrics]
    # Support both new (evidence_hit@k) and legacy (groundedness) keys
    evidence_values = [
        m.get(evidence_hit_key, m.get('groundedness', 0.0))
        for m in per_question_metrics
    ]
    mrr_values = [m.get('mrr', 0.0) for m in per_question_metrics]

    return AggregatedMetrics(
        precision_at_k=precision_at_k,
        recall_at_k=recall_at_k,
        exact_match=sum(em_values) / n,
        token_f1=sum(f1_values) / n,
        evidence_hit_at_10=sum(evidence_values) / n,
        mrr=sum(mrr_values) / n,
        total_questions=n,
    )
