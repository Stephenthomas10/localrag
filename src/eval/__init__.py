"""Evaluation module for RAG benchmarking."""

from .dataset_manifest import DatasetManifest, load_manifest
from .question_schema import Question, Evidence, load_questions
from .metrics import (
    compute_precision_at_k,
    compute_recall_at_k,
    compute_exact_match,
    compute_token_f1,
    compute_groundedness,
)
from .evaluate import run_evaluation, EvalConfig, EvalResult
from .ablations import run_ablations, AblationConfig
from .latency import LatencyTracker

__all__ = [
    "DatasetManifest",
    "load_manifest",
    "Question",
    "Evidence",
    "load_questions",
    "compute_precision_at_k",
    "compute_recall_at_k",
    "compute_exact_match",
    "compute_token_f1",
    "compute_groundedness",
    "run_evaluation",
    "EvalConfig",
    "EvalResult",
    "run_ablations",
    "AblationConfig",
    "LatencyTracker",
]
