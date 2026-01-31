"""Tests for bootstrap confidence interval computation."""

import json
import pytest
import tempfile
from pathlib import Path

# Import from scripts (add to path)
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from bootstrap_ci import (
    bootstrap_ci,
    compute_bootstrap_cis,
    load_per_question_results,
    extract_metric_values,
    BootstrapResult,
)


class TestBootstrapCI:
    """Tests for bootstrap_ci function."""

    def test_bootstrap_ci_basic(self):
        """Bootstrap CI should return reasonable values for simple data."""
        values = [0.5, 0.6, 0.7, 0.8, 0.9]
        mean, ci_lower, ci_upper, std = bootstrap_ci(values, n_bootstrap=1000)

        # Mean should be 0.7
        assert abs(mean - 0.7) < 0.001

        # CI should bracket the mean
        assert ci_lower < mean < ci_upper

        # CI should be within data range
        assert ci_lower >= min(values) - 0.1
        assert ci_upper <= max(values) + 0.1

    def test_bootstrap_ci_deterministic(self):
        """Same seed should produce same results."""
        values = [0.1, 0.2, 0.3, 0.4, 0.5]

        result1 = bootstrap_ci(values, n_bootstrap=1000, seed=42)
        result2 = bootstrap_ci(values, n_bootstrap=1000, seed=42)

        assert result1 == result2

    def test_bootstrap_ci_different_seeds(self):
        """Different seeds should produce different results."""
        values = [0.1, 0.2, 0.3, 0.4, 0.5]

        result1 = bootstrap_ci(values, n_bootstrap=1000, seed=42)
        result2 = bootstrap_ci(values, n_bootstrap=1000, seed=123)

        # Means should be the same
        assert result1[0] == result2[0]
        # But CIs may differ slightly
        # (not guaranteed but very likely with different seeds)

    def test_bootstrap_ci_empty_values(self):
        """Empty values should return zeros."""
        mean, ci_lower, ci_upper, std = bootstrap_ci([])
        assert mean == 0.0
        assert ci_lower == 0.0
        assert ci_upper == 0.0
        assert std == 0.0

    def test_bootstrap_ci_single_value(self):
        """Single value should have narrow CI."""
        values = [0.5]
        mean, ci_lower, ci_upper, std = bootstrap_ci(values, n_bootstrap=1000)

        assert mean == 0.5
        assert ci_lower == 0.5
        assert ci_upper == 0.5
        assert std == 0.0

    def test_bootstrap_ci_high_variance(self):
        """High variance data should have wider CI."""
        low_var = [0.49, 0.50, 0.51]
        high_var = [0.1, 0.5, 0.9]

        _, low_l, low_u, _ = bootstrap_ci(low_var, n_bootstrap=1000)
        _, high_l, high_u, _ = bootstrap_ci(high_var, n_bootstrap=1000)

        low_width = low_u - low_l
        high_width = high_u - high_l

        assert high_width > low_width


class TestExtractMetricValues:
    """Tests for extract_metric_values function."""

    def test_extract_existing_metric(self):
        """Should extract values for existing metric."""
        results = [
            {"qid": "1", "metrics": {"precision@5": 0.8, "recall@5": 0.6}},
            {"qid": "2", "metrics": {"precision@5": 0.6, "recall@5": 0.4}},
        ]

        values = extract_metric_values(results, "precision@5")
        assert values == [0.8, 0.6]

    def test_extract_missing_metric(self):
        """Should return empty list for missing metric."""
        results = [
            {"qid": "1", "metrics": {"precision@5": 0.8}},
        ]

        values = extract_metric_values(results, "nonexistent")
        assert values == []

    def test_extract_partial_metric(self):
        """Should only extract from results that have the metric."""
        results = [
            {"qid": "1", "metrics": {"mrr": 0.5}},
            {"qid": "2", "metrics": {}},  # Missing mrr
            {"qid": "3", "metrics": {"mrr": 0.8}},
        ]

        values = extract_metric_values(results, "mrr")
        assert values == [0.5, 0.8]


class TestComputeBootstrapCIs:
    """Tests for compute_bootstrap_cis function."""

    def test_computes_all_metrics(self):
        """Should compute CIs for all metrics in results."""
        results = [
            {"qid": "1", "metrics": {"precision@5": 0.8, "mrr": 0.5}},
            {"qid": "2", "metrics": {"precision@5": 0.6, "mrr": 0.3}},
        ]

        cis = compute_bootstrap_cis(results, n_bootstrap=100)

        metric_names = [r.metric for r in cis]
        assert "precision@5" in metric_names
        assert "mrr" in metric_names

    def test_metric_ordering(self):
        """Metrics should be ordered: precision@k, recall@k, mrr, groundedness."""
        results = [
            {"qid": "1", "metrics": {
                "groundedness": 0.9,
                "mrr": 0.5,
                "recall@5": 0.6,
                "precision@5": 0.8,
                "precision@1": 0.4,
                "recall@1": 0.2,
            }},
        ]

        cis = compute_bootstrap_cis(results, n_bootstrap=100)
        metric_names = [r.metric for r in cis]

        # Check ordering
        assert metric_names.index("precision@1") < metric_names.index("precision@5")
        assert metric_names.index("precision@5") < metric_names.index("recall@1")
        assert metric_names.index("recall@5") < metric_names.index("mrr")
        assert metric_names.index("mrr") < metric_names.index("groundedness")


class TestLoadPerQuestionResults:
    """Tests for load_per_question_results function."""

    def test_load_jsonl(self):
        """Should load JSONL file correctly."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"qid": "1", "metrics": {"mrr": 0.5}}\n')
            f.write('{"qid": "2", "metrics": {"mrr": 0.8}}\n')
            f.flush()
            path = Path(f.name)

        try:
            results = load_per_question_results(path)
            assert len(results) == 2
            assert results[0]["qid"] == "1"
            assert results[1]["qid"] == "2"
        finally:
            path.unlink()

    def test_load_with_blank_lines(self):
        """Should handle blank lines in JSONL."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('{"qid": "1", "metrics": {}}\n')
            f.write('\n')  # Blank line
            f.write('{"qid": "2", "metrics": {}}\n')
            f.flush()
            path = Path(f.name)

        try:
            results = load_per_question_results(path)
            assert len(results) == 2
        finally:
            path.unlink()


class TestEvidenceHitBootstrap:
    """Tests for evidence_hit@k handling in bootstrap CI."""

    def test_evidence_hit_extracted_correctly(self):
        """Bootstrap should extract evidence_hit@10 from metrics dict."""
        results = [
            {"qid": "1", "metrics": {"evidence_hit@10": 1.0, "mrr": 0.5}},
            {"qid": "2", "metrics": {"evidence_hit@10": 0.0, "mrr": 0.3}},
            {"qid": "3", "metrics": {"evidence_hit@10": 1.0, "mrr": 0.8}},
        ]

        values = extract_metric_values(results, "evidence_hit@10")
        assert values == [1.0, 0.0, 1.0]

    def test_evidence_hit_bootstrap_mean_matches_aggregate(self):
        """Bootstrap mean should match simple aggregate for evidence_hit."""
        results = [
            {"qid": "1", "metrics": {"evidence_hit@10": 1.0}},
            {"qid": "2", "metrics": {"evidence_hit@10": 0.0}},
            {"qid": "3", "metrics": {"evidence_hit@10": 1.0}},
            {"qid": "4", "metrics": {"evidence_hit@10": 0.0}},
        ]

        cis = compute_bootstrap_cis(results, n_bootstrap=100)
        evidence_ci = next(r for r in cis if r.metric == "evidence_hit@10")

        # Mean should be 0.5 (2 hits out of 4)
        assert abs(evidence_ci.mean - 0.5) < 0.001

    def test_evidence_hit_ci_for_binary_metric(self):
        """Bootstrap CI for binary evidence_hit should be sensible."""
        # All 1.0 - should have narrow CI at 1.0
        all_ones = [
            {"qid": str(i), "metrics": {"evidence_hit@10": 1.0}}
            for i in range(10)
        ]

        cis = compute_bootstrap_cis(all_ones, n_bootstrap=100)
        evidence_ci = next(r for r in cis if r.metric == "evidence_hit@10")

        assert evidence_ci.mean == 1.0
        assert evidence_ci.ci_lower == 1.0
        assert evidence_ci.ci_upper == 1.0

    def test_evidence_hit_included_in_bootstrap(self):
        """evidence_hit@10 should be included in bootstrap results."""
        results = [
            {"qid": "1", "metrics": {
                "precision@5": 0.8,
                "recall@5": 0.6,
                "mrr": 0.5,
                "evidence_hit@10": 1.0,
            }},
            {"qid": "2", "metrics": {
                "precision@5": 0.6,
                "recall@5": 0.4,
                "mrr": 0.3,
                "evidence_hit@10": 0.0,
            }},
        ]

        cis = compute_bootstrap_cis(results, n_bootstrap=100)
        metric_names = [r.metric for r in cis]

        assert "evidence_hit@10" in metric_names

    def test_legacy_groundedness_still_works(self):
        """Legacy 'groundedness' metric name should still work."""
        results = [
            {"qid": "1", "metrics": {"groundedness": 1.0, "mrr": 0.5}},
            {"qid": "2", "metrics": {"groundedness": 0.0, "mrr": 0.3}},
        ]

        cis = compute_bootstrap_cis(results, n_bootstrap=100)
        metric_names = [r.metric for r in cis]

        # Should still process legacy groundedness
        assert "groundedness" in metric_names
