#!/usr/bin/env python3
"""Bootstrap confidence interval computation for evaluation metrics.

Usage:
    python scripts/bootstrap_ci.py path/to/per_q_results.jsonl [--n-bootstrap 10000] [--ci 95]

Outputs:
    - Prints table with metric, mean, 95% CI
    - Saves bootstrap_ci.json with full results
"""

import argparse
import json
import random
import sys
from pathlib import Path
from dataclasses import dataclass


@dataclass
class BootstrapResult:
    """Result of bootstrap CI computation."""
    metric: str
    mean: float
    ci_lower: float
    ci_upper: float
    std: float
    n_samples: int
    n_bootstrap: int
    ci_level: float


def load_per_question_results(path: Path) -> list[dict]:
    """Load per-question results from JSONL file."""
    results = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    return results


def extract_metric_values(results: list[dict], metric_name: str) -> list[float]:
    """Extract values for a specific metric from per-question results."""
    values = []
    for r in results:
        metrics = r.get('metrics', {})
        if metric_name in metrics:
            values.append(metrics[metric_name])
    return values


def bootstrap_ci(
    values: list[float],
    n_bootstrap: int = 10000,
    ci_level: float = 95,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Compute bootstrap confidence interval.

    Args:
        values: Sample values
        n_bootstrap: Number of bootstrap iterations
        ci_level: Confidence level (e.g., 95 for 95% CI)
        seed: Random seed for reproducibility

    Returns:
        Tuple of (mean, ci_lower, ci_upper, std)
    """
    if not values:
        return 0.0, 0.0, 0.0, 0.0

    random.seed(seed)
    n = len(values)

    # Bootstrap resampling
    bootstrap_means = []
    for _ in range(n_bootstrap):
        # Sample with replacement
        sample = [values[random.randint(0, n - 1)] for _ in range(n)]
        bootstrap_means.append(sum(sample) / n)

    # Sort for percentile computation
    bootstrap_means.sort()

    # Compute percentiles
    alpha = (100 - ci_level) / 2
    lower_idx = int(n_bootstrap * alpha / 100)
    upper_idx = int(n_bootstrap * (100 - alpha) / 100) - 1

    mean = sum(values) / n
    ci_lower = bootstrap_means[lower_idx]
    ci_upper = bootstrap_means[upper_idx]

    # Compute standard deviation of bootstrap distribution
    bootstrap_mean = sum(bootstrap_means) / len(bootstrap_means)
    variance = sum((x - bootstrap_mean) ** 2 for x in bootstrap_means) / len(bootstrap_means)
    std = variance ** 0.5

    return mean, ci_lower, ci_upper, std


def compute_bootstrap_cis(
    results: list[dict],
    n_bootstrap: int = 10000,
    ci_level: float = 95,
) -> list[BootstrapResult]:
    """Compute bootstrap CIs for all metrics in the results."""
    # Safety check: ensure evidence_hit or groundedness is present
    # Support both new (evidence_hit@k) and legacy (groundedness) names
    evidence_count = sum(
        1 for r in results
        if any(k.startswith('evidence_hit@') or k == 'groundedness'
               for k in r.get('metrics', {}).keys())
    )
    if evidence_count == 0 and results:
        print("WARNING: 'evidence_hit@k' not found in any question metrics.", file=sys.stderr)
        print("  Ensure evaluation was run with compute_groundedness=True.", file=sys.stderr)
    elif evidence_count < len(results):
        print(f"WARNING: 'evidence_hit@k' found in {evidence_count}/{len(results)} questions.", file=sys.stderr)

    # Collect all metric names
    metric_names = set()
    for r in results:
        metric_names.update(r.get('metrics', {}).keys())

    # Sort metrics for consistent output
    # Put precision@k, recall@k first, then mrr, then evidence_hit@k
    def metric_sort_key(m):
        if m.startswith('precision@'):
            return (0, int(m.split('@')[1]))
        elif m.startswith('recall@'):
            return (1, int(m.split('@')[1]))
        elif m == 'mrr':
            return (2, 0)
        elif m.startswith('evidence_hit@'):
            return (3, int(m.split('@')[1]))
        elif m == 'groundedness':  # Legacy support
            return (3, 10)
        else:
            return (4, m)

    sorted_metrics = sorted(metric_names, key=metric_sort_key)

    bootstrap_results = []
    for metric in sorted_metrics:
        values = extract_metric_values(results, metric)
        if not values:
            continue

        mean, ci_lower, ci_upper, std = bootstrap_ci(
            values, n_bootstrap=n_bootstrap, ci_level=ci_level
        )

        bootstrap_results.append(BootstrapResult(
            metric=metric,
            mean=mean,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            std=std,
            n_samples=len(values),
            n_bootstrap=n_bootstrap,
            ci_level=ci_level,
        ))

    return bootstrap_results


def print_results_table(results: list[BootstrapResult]):
    """Print results as a formatted table."""
    print()
    print("=" * 70)
    print(f"{'Metric':<20} {'Mean':>10} {'95% CI':>20} {'Std':>10}")
    print("-" * 70)

    for r in results:
        ci_str = f"[{r.ci_lower:.4f}, {r.ci_upper:.4f}]"
        print(f"{r.metric:<20} {r.mean:>10.4f} {ci_str:>20} {r.std:>10.4f}")

    print("=" * 70)
    if results:
        print(f"n_samples={results[0].n_samples}, n_bootstrap={results[0].n_bootstrap}")
    print()


def save_results_json(results: list[BootstrapResult], output_path: Path):
    """Save results to JSON file."""
    data = {
        "bootstrap_results": [
            {
                "metric": r.metric,
                "mean": r.mean,
                "ci_lower": r.ci_lower,
                "ci_upper": r.ci_upper,
                "std": r.std,
                "n_samples": r.n_samples,
                "n_bootstrap": r.n_bootstrap,
                "ci_level": r.ci_level,
            }
            for r in results
        ]
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)

    print(f"Saved bootstrap results to {output_path}")


def format_latex_table(results: list[BootstrapResult]) -> str:
    """Format results as LaTeX table for papers."""
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Retrieval Evaluation Results}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Metric & Mean & 95\% CI \\",
        r"\midrule",
    ]

    for r in results:
        # Format metric name for LaTeX
        metric_latex = r.metric.replace('@', r'@').replace('_', r'\_')
        ci_str = f"[{r.ci_lower:.3f}, {r.ci_upper:.3f}]"
        lines.append(f"{metric_latex} & {r.mean:.3f} & {ci_str} \\\\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(
        description='Compute bootstrap confidence intervals for evaluation metrics'
    )
    parser.add_argument(
        'input_path',
        type=Path,
        help='Path to per_q_results.jsonl file'
    )
    parser.add_argument(
        '--n-bootstrap',
        type=int,
        default=10000,
        help='Number of bootstrap iterations (default: 10000)'
    )
    parser.add_argument(
        '--ci',
        type=float,
        default=95,
        help='Confidence level (default: 95)'
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=None,
        help='Output JSON path (default: same dir as input, bootstrap_ci.json)'
    )
    parser.add_argument(
        '--latex',
        action='store_true',
        help='Also output LaTeX table'
    )

    args = parser.parse_args()

    if not args.input_path.exists():
        print(f"Error: Input file not found: {args.input_path}", file=sys.stderr)
        sys.exit(1)

    # Load data
    print(f"Loading results from {args.input_path}...")
    results = load_per_question_results(args.input_path)
    print(f"Loaded {len(results)} question results")

    # Compute bootstrap CIs
    print(f"Computing bootstrap CIs (n={args.n_bootstrap}, ci={args.ci}%)...")
    bootstrap_results = compute_bootstrap_cis(
        results,
        n_bootstrap=args.n_bootstrap,
        ci_level=args.ci,
    )

    # Print table
    print_results_table(bootstrap_results)

    # Save JSON
    output_path = args.output or args.input_path.parent / "bootstrap_ci.json"
    save_results_json(bootstrap_results, output_path)

    # Optionally output LaTeX
    if args.latex:
        latex_table = format_latex_table(bootstrap_results)
        latex_path = output_path.with_suffix('.tex')
        with open(latex_path, 'w', encoding='utf-8') as f:
            f.write(latex_table)
        print(f"Saved LaTeX table to {latex_path}")
        print()
        print("LaTeX table:")
        print(latex_table)


if __name__ == '__main__':
    main()
