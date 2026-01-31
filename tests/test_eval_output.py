"""Tests for evaluation output format (submission-safe)."""

import json
import pytest
import tempfile
from pathlib import Path


class TestEvalConfig:
    """Tests for EvalConfig dataclass."""

    def test_eval_config_defaults(self):
        """EvalConfig should have retrieval-only defaults."""
        from src.eval.evaluate import EvalConfig

        config = EvalConfig()

        # Should default to retrieval mode
        assert config.eval_mode == "retrieval"
        assert config.retrieval_mode == "hybrid"

        # Should NOT have exact_match or token_f1 computation flags
        assert not hasattr(config, 'compute_exact_match')
        assert not hasattr(config, 'compute_token_f1')

        # Should have groundedness
        assert config.compute_groundedness is True

    def test_eval_config_k_values(self):
        """EvalConfig should have default k values."""
        from src.eval.evaluate import EvalConfig

        config = EvalConfig()
        assert config.k_values == [1, 3, 5, 10]


class TestQuestionResult:
    """Tests for QuestionResult dataclass."""

    def test_question_result_has_timing_fields(self):
        """QuestionResult should have per-question timing fields."""
        from src.eval.evaluate import QuestionResult

        result = QuestionResult(
            qid="test",
            question="test question",
            retrieved_ids=[],
            retrieved_texts=[],
        )

        # Should have timing fields with defaults
        assert result.retrieval_time_ms == 0.0
        assert result.rerank_time_ms == 0.0
        assert result.total_time_ms == 0.0


class TestEvalResult:
    """Tests for EvalResult dataclass."""

    def test_eval_result_has_timing_fields(self):
        """EvalResult should have run-level timing fields."""
        from src.eval.evaluate import EvalResult, EvalConfig

        result = EvalResult(config=EvalConfig())

        # Should have timing fields
        assert result.init_time_s == 0.0
        assert result.eval_time_s == 0.0
        assert result.total_time == 0.0


class TestMetricsJsonFormat:
    """Tests for metrics.json output format."""

    def test_metrics_json_has_run_metadata(self):
        """metrics.json should include run metadata for reproducibility."""
        # This test verifies the expected structure
        expected_fields = [
            "eval_mode",
            "retrieval_mode",
            "rerank_enabled",
            "k_values",
            "precision_at_k",
            "recall_at_k",
            "mrr",
            "groundedness",
            "total_questions",
            "total_time_s",
            "latency_stats",
        ]

        # Verify by importing and checking structure
        from src.eval.evaluate import EvalConfig, EvalResult

        config = EvalConfig()
        result = EvalResult(config=config)

        # These attributes should exist
        assert hasattr(config, 'eval_mode')
        assert hasattr(config, 'retrieval_mode')
        assert hasattr(config, 'rerank')
        assert hasattr(result, 'total_time')
        assert hasattr(result, 'latency_stats')

    def test_metrics_json_no_misleading_qa_metrics(self):
        """metrics.json should NOT include exact_match or token_f1."""
        # In retrieval-only mode, these metrics are misleading
        # They compare gold answer to retrieved context, not LLM answer to gold

        from src.eval.evaluate import EvalConfig

        config = EvalConfig()

        # Should NOT have these fields
        assert not hasattr(config, 'compute_exact_match')
        assert not hasattr(config, 'compute_token_f1')


class TestPerQuestionJsonlFormat:
    """Tests for per_q_results.jsonl output format."""

    def test_per_question_has_timing(self):
        """Each question result should have timing fields."""
        from src.eval.evaluate import QuestionResult

        result = QuestionResult(
            qid="q1",
            question="What is X?",
            retrieved_ids=["chunk1", "chunk2"],
            retrieved_texts=["text1", "text2"],
            retrieval_time_ms=50.5,
            rerank_time_ms=25.3,
            total_time_ms=80.1,
        )

        # Simulate JSON serialization
        data = {
            "qid": result.qid,
            "question": result.question,
            "retrieved_ids": result.retrieved_ids,
            "metrics": result.metrics,
            "retrieval_time_ms": result.retrieval_time_ms,
            "rerank_time_ms": result.rerank_time_ms,
            "total_time_ms": result.total_time_ms,
        }

        # Verify timing is included
        assert "retrieval_time_ms" in data
        assert "rerank_time_ms" in data
        assert "total_time_ms" in data

        # Verify values
        assert data["retrieval_time_ms"] == 50.5
        assert data["rerank_time_ms"] == 25.3
        assert data["total_time_ms"] == 80.1

    def test_per_question_has_run_metadata(self):
        """Each question result line should include run metadata."""
        # This allows filtering/grouping when combining multiple runs
        from src.eval.evaluate import EvalConfig

        config = EvalConfig(
            eval_mode="retrieval",
            retrieval_mode="hybrid",
            rerank=True,
        )

        # Simulate what _save_eval_results does
        data = {
            "eval_mode": config.eval_mode,
            "retrieval_mode": config.retrieval_mode,
            "rerank_enabled": config.rerank,
        }

        assert data["eval_mode"] == "retrieval"
        assert data["retrieval_mode"] == "hybrid"
        assert data["rerank_enabled"] is True


class TestTimingLogging:
    """Tests for timing log output."""

    def test_latency_tracker_integration(self):
        """LatencyTracker should track retrieval and rerank separately."""
        from src.eval.latency import LatencyTracker
        import time

        tracker = LatencyTracker()

        # Simulate retrieval
        with tracker.track("retrieval", {"qid": "q1"}):
            time.sleep(0.01)  # 10ms

        # Simulate rerank
        with tracker.track("rerank", {"qid": "q1"}):
            time.sleep(0.005)  # 5ms

        stats = tracker.get_stats()

        assert "retrieval" in stats
        assert "rerank" in stats
        assert stats["retrieval"].count == 1
        assert stats["rerank"].count == 1
        assert stats["retrieval"].mean_ms > 0
        assert stats["rerank"].mean_ms > 0


class TestColdStartTiming:
    """Tests for cold-start timing dataclass."""

    def test_cold_start_timing_defaults(self):
        """ColdStartTiming should have zero defaults."""
        from src.eval.evaluate import ColdStartTiming

        cs = ColdStartTiming()
        assert cs.index_load_time_ms == 0.0
        assert cs.embed_model_load_time_ms == 0.0
        assert cs.rerank_model_load_time_ms == 0.0
        assert cs.total_ms == 0.0

    def test_cold_start_timing_total(self):
        """ColdStartTiming.total_ms should sum components."""
        from src.eval.evaluate import ColdStartTiming

        cs = ColdStartTiming(
            index_load_time_ms=100.0,
            embed_model_load_time_ms=200.0,
            rerank_model_load_time_ms=50.0,
        )
        assert cs.total_ms == 350.0

    def test_eval_result_has_cold_start(self):
        """EvalResult should have cold_start field."""
        from src.eval.evaluate import EvalResult, EvalConfig, ColdStartTiming

        cs = ColdStartTiming(index_load_time_ms=100.0)
        result = EvalResult(config=EvalConfig(), cold_start=cs)

        assert result.cold_start.index_load_time_ms == 100.0
        assert hasattr(result, 'eval_loop_time_ms')


class TestEvidenceHitUnified:
    """Tests for unified evidence_hit@k definition (renamed from groundedness)."""

    def test_evidence_hit_binary_hit(self):
        """evidence_hit@k should be 1.0 if any gold chunk in top-k."""
        from src.eval.metrics import compute_evidence_hit

        retrieved_ids = ["chunk_a", "chunk_b", "chunk_c"]
        gold_ids = {"chunk_b", "chunk_d"}  # chunk_b is in retrieved

        result = compute_evidence_hit(retrieved_ids, gold_ids, k=3)
        assert result.value == 1.0
        assert result.details["hit"] is True
        assert result.name == "evidence_hit@3"

    def test_evidence_hit_binary_miss(self):
        """evidence_hit@k should be 0.0 if no gold chunk in top-k."""
        from src.eval.metrics import compute_evidence_hit

        retrieved_ids = ["chunk_a", "chunk_b", "chunk_c"]
        gold_ids = {"chunk_x", "chunk_y"}  # None in retrieved

        result = compute_evidence_hit(retrieved_ids, gold_ids, k=3)
        assert result.value == 0.0
        assert result.details["hit"] is False

    def test_evidence_hit_respects_k(self):
        """evidence_hit@k should only consider top-k results."""
        from src.eval.metrics import compute_evidence_hit

        retrieved_ids = ["chunk_a", "chunk_b", "chunk_c", "chunk_gold"]
        gold_ids = {"chunk_gold"}  # Only at position 4

        # k=3: miss (chunk_gold is at position 4)
        result_k3 = compute_evidence_hit(retrieved_ids, gold_ids, k=3)
        assert result_k3.value == 0.0

        # k=4: hit
        result_k4 = compute_evidence_hit(retrieved_ids, gold_ids, k=4)
        assert result_k4.value == 1.0

    def test_evidence_hit_empty_gold(self):
        """evidence_hit@k should be 1.0 if no gold IDs (nothing to miss)."""
        from src.eval.metrics import compute_evidence_hit

        retrieved_ids = ["chunk_a", "chunk_b"]
        gold_ids = set()

        result = compute_evidence_hit(retrieved_ids, gold_ids, k=2)
        assert result.value == 1.0

    def test_evidence_hit_uses_same_ids_as_precision_recall(self):
        """evidence_hit@k should use same gold_ids as precision/recall metrics."""
        from src.eval.metrics import (
            compute_evidence_hit,
            compute_precision_at_k,
            compute_recall_at_k,
        )

        retrieved_ids = ["chunk_a", "gold_1", "chunk_b"]
        gold_ids = {"gold_1", "gold_2"}

        # All use the same gold_ids
        evidence = compute_evidence_hit(retrieved_ids, gold_ids, k=3)
        prec = compute_precision_at_k(retrieved_ids, gold_ids, k=3)
        rec = compute_recall_at_k(retrieved_ids, gold_ids, k=3)

        # If precision@k > 0, then evidence_hit should be 1.0
        assert prec.value > 0
        assert evidence.value == 1.0

    def test_evidence_hit_aggregation_is_mean(self):
        """Aggregated evidence_hit should be mean of per-question values."""
        from src.eval.metrics import aggregate_metrics

        per_q_metrics = [
            {"evidence_hit@10": 1.0, "mrr": 0.5},
            {"evidence_hit@10": 0.0, "mrr": 0.3},
            {"evidence_hit@10": 1.0, "mrr": 0.8},
            {"evidence_hit@10": 0.0, "mrr": 0.0},
        ]

        agg = aggregate_metrics(per_q_metrics, k_values=[1, 3, 5, 10])

        # Mean of [1.0, 0.0, 1.0, 0.0] = 0.5
        assert agg.evidence_hit_at_10 == 0.5

    def test_backwards_compat_groundedness_alias(self):
        """AggregatedMetrics.groundedness should be an alias for evidence_hit_at_10."""
        from src.eval.metrics import aggregate_metrics

        per_q_metrics = [
            {"evidence_hit@10": 0.75, "mrr": 0.5},
        ]

        agg = aggregate_metrics(per_q_metrics, k_values=[1, 3, 5, 10])

        # Both should return the same value
        assert agg.evidence_hit_at_10 == 0.75
        assert agg.groundedness == 0.75


class TestMetricsJsonTimingFields:
    """Tests for new timing fields in metrics.json."""

    def test_eval_result_has_all_timing_fields(self):
        """EvalResult should have all required timing fields."""
        from src.eval.evaluate import EvalResult, EvalConfig, ColdStartTiming

        cs = ColdStartTiming(
            index_load_time_ms=100.0,
            embed_model_load_time_ms=500.0,
            rerank_model_load_time_ms=200.0,
        )
        result = EvalResult(
            config=EvalConfig(),
            cold_start=cs,
            eval_loop_time_ms=1000.0,
        )

        # Cold start fields
        assert result.cold_start.total_ms == 800.0

        # Legacy fields should derive from cold_start
        result.init_time_s = cs.total_ms / 1000  # Simulating what run_evaluation does
        assert result.init_time_s == 0.8

    def test_cold_start_greater_than_components(self):
        """cold_start_total should be >= any individual component."""
        from src.eval.evaluate import ColdStartTiming

        cs = ColdStartTiming(
            index_load_time_ms=100.0,
            embed_model_load_time_ms=500.0,
            rerank_model_load_time_ms=0.0,
        )

        assert cs.total_ms >= cs.index_load_time_ms
        assert cs.total_ms >= cs.embed_model_load_time_ms
        assert cs.total_ms >= cs.rerank_model_load_time_ms

    def test_timing_invariant_total_equals_cold_plus_eval(self):
        """total_time_ms should equal cold_start_total_time_ms + eval_loop_time_ms."""
        from src.eval.evaluate import EvalResult, EvalConfig, ColdStartTiming

        cs = ColdStartTiming(
            index_load_time_ms=150.0,
            embed_model_load_time_ms=4500.0,
            rerank_model_load_time_ms=250.0,
        )
        eval_loop_ms = 2000.0

        result = EvalResult(
            config=EvalConfig(),
            cold_start=cs,
            eval_loop_time_ms=eval_loop_ms,
        )

        # INVARIANT: total = cold_start + eval_loop
        expected_total_ms = cs.total_ms + eval_loop_ms
        assert expected_total_ms == 4900.0 + 2000.0  # 6900.0

        # This is what _save_eval_results should output
        total_time_ms = result.cold_start.total_ms + result.eval_loop_time_ms
        total_time_s = total_time_ms / 1000

        assert total_time_ms == 6900.0
        assert abs(total_time_s - 6.9) < 0.001

    def test_legacy_timing_fields_derived_correctly(self):
        """Legacy timing fields (seconds) should be derived from millisecond fields."""
        from src.eval.evaluate import ColdStartTiming

        cs = ColdStartTiming(
            index_load_time_ms=100.0,
            embed_model_load_time_ms=4570.0,  # 4.57s embed load
            rerank_model_load_time_ms=0.0,
        )
        eval_loop_ms = 1500.0

        # These are the invariants that _save_eval_results should maintain:
        # total_time_s = (cold_start + eval_loop) / 1000
        # init_time_s = cold_start / 1000
        # eval_time_s = eval_loop / 1000

        total_time_ms = cs.total_ms + eval_loop_ms
        total_time_s = total_time_ms / 1000
        init_time_s = cs.total_ms / 1000
        eval_time_s = eval_loop_ms / 1000

        # Verify invariant: total = init + eval
        assert abs(total_time_s - (init_time_s + eval_time_s)) < 0.001
        assert init_time_s == 4.67  # 4670 / 1000
        assert eval_time_s == 1.5
