#!/usr/bin/env python3
"""
Paper analysis script for OCR-aware document quality detection.

Generates paper-ready artifacts:
    - document_quality_summary.csv
    - page_quality_class_distribution.csv
    - document_quality_distribution.png
    - document_quality_vs_retrieval_metrics.csv (if eval data available)

Usage:
    python scripts/analyze_doc_quality.py [--pdf-dir data/pdfs] [--output-dir data/outputs/doc_quality]
    python scripts/analyze_doc_quality.py --eval-dir data/outputs/eval [--chunk-lookup data/outputs/indices/chunk_lookup.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ingestion.doc_quality import (
    analyze_corpus_quality,
    write_quality_outputs,
    DocumentQualitySummary,
    PageQualityFeatures,
    is_ingestion_related_failure,
)


def generate_page_class_distribution(
    page_features: list[PageQualityFeatures],
    output_dir: Path,
) -> Path:
    """Generate page_quality_class_distribution.csv."""
    class_counts = Counter(f.page_quality_class for f in page_features)
    total = len(page_features)

    rows = []
    for cls in ["digital_clean", "digital_noisy", "low_text", "likely_scanned", "mixed_or_uncertain"]:
        count = class_counts.get(cls, 0)
        rows.append({
            "quality_class": cls,
            "page_count": count,
            "fraction": round(count / max(total, 1), 4),
        })

    out_path = output_dir / "page_quality_class_distribution.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["quality_class", "page_count", "fraction"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"  Wrote page class distribution: {out_path}")
    return out_path


def generate_document_quality_summary(
    doc_summaries: list[DocumentQualitySummary],
    output_dir: Path,
) -> Path:
    """Generate document_quality_summary.csv with corpus-level stats."""
    class_counts = Counter(d.dominant_document_quality_class for d in doc_summaries)
    total_docs = len(doc_summaries)
    all_scores = [d.mean_page_quality_score for d in doc_summaries]

    rows = [
        {"metric": "total_documents", "value": total_docs},
        {"metric": "corpus_mean_quality_score", "value": round(mean(all_scores), 4) if all_scores else 0},
        {"metric": "corpus_median_quality_score", "value": round(median(all_scores), 4) if all_scores else 0},
        {"metric": "corpus_min_quality_score", "value": round(min(all_scores), 4) if all_scores else 0},
        {"metric": "corpus_max_quality_score", "value": round(max(all_scores), 4) if all_scores else 0},
    ]
    for cls in ["digital_clean", "digital_noisy", "mixed_quality", "mostly_scanned", "poor_extractability"]:
        rows.append({"metric": f"docs_{cls}", "value": class_counts.get(cls, 0)})

    out_path = output_dir / "document_quality_summary.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"  Wrote document quality summary: {out_path}")
    return out_path


def generate_quality_distribution_plot(
    doc_summaries: list[DocumentQualitySummary],
    output_dir: Path,
) -> Path | None:
    """Generate document_quality_distribution.png bar chart."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib not available, skipping plot generation")
        return None

    class_counts = Counter(d.dominant_document_quality_class for d in doc_summaries)
    classes = ["digital_clean", "digital_noisy", "mixed_quality", "mostly_scanned", "poor_extractability"]
    counts = [class_counts.get(c, 0) for c in classes]
    labels = [c.replace("_", "\n") for c in classes]
    colors = ["#2ecc71", "#f39c12", "#3498db", "#e74c3c", "#95a5a6"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, counts, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Number of Documents")
    ax.set_title("Document Quality Classification Distribution")
    ax.set_xlabel("Quality Class")

    for bar, count in zip(bars, counts):
        if count > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                str(count),
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

    plt.tight_layout()
    out_path = output_dir / "document_quality_distribution.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Wrote quality distribution plot: {out_path}")
    return out_path


def correlate_with_eval(
    doc_summaries: list[DocumentQualitySummary],
    eval_dir: Path,
    chunk_lookup_path: Path | None,
    output_dir: Path,
) -> Path | None:
    """
    Correlate document quality with evaluation metrics.

    Reads per_question_results.jsonl and maps questions to source documents
    via evidence PDF fields. Produces document_quality_vs_retrieval_metrics.csv.
    """
    per_q_path = eval_dir / "per_question_results.jsonl"
    if not per_q_path.exists():
        print(f"  [SKIP] No per_question_results.jsonl found at {per_q_path}")
        return None

    # Build doc quality lookup
    doc_quality_map = {}
    for ds in doc_summaries:
        doc_quality_map[ds.document_id] = ds
        doc_quality_map[Path(ds.source_path).name] = ds

    # Read per-question results
    questions = []
    with open(per_q_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                q = json.loads(line)
                # Handle nested metrics
                if "metrics" in q and isinstance(q["metrics"], dict):
                    for k, v in q["metrics"].items():
                        if k not in q:
                            q[k] = v
                questions.append(q)

    if not questions:
        print("  [SKIP] No questions found in per_question_results.jsonl")
        return None

    # Map questions to doc quality via pdf_set or evidence
    rows = []
    for q in questions:
        # Determine source PDFs
        source_pdfs = q.get("pdf_set", [])
        if not source_pdfs and "evidence" in q:
            for ev in q["evidence"]:
                if isinstance(ev, dict) and "pdf" in ev:
                    source_pdfs.append(ev["pdf"])

        # Find quality for source docs
        quality_classes = []
        quality_scores = []
        for pdf_name in source_pdfs:
            ds = doc_quality_map.get(pdf_name) or doc_quality_map.get(Path(pdf_name).stem)
            if ds:
                quality_classes.append(ds.dominant_document_quality_class)
                quality_scores.append(ds.mean_page_quality_score)

        if not quality_classes:
            continue

        row = {
            "qid": q.get("qid", ""),
            "source_pdfs": ";".join(source_pdfs),
            "doc_quality_class": quality_classes[0] if len(quality_classes) == 1 else "mixed",
            "doc_quality_score": round(mean(quality_scores), 4),
            "precision_at_1": q.get("precision_at_1", q.get("precision@1", "")),
            "recall_at_10": q.get("recall_at_10", q.get("recall@10", "")),
            "evidence_hit_at_10": q.get("evidence_hit_at_10", q.get("evidence_hit@10", "")),
            "mrr": q.get("mrr", ""),
            "token_f1": q.get("token_f1", ""),
        }
        rows.append(row)

    if not rows:
        print("  [SKIP] Could not map any questions to document quality data")
        return None

    out_path = output_dir / "document_quality_vs_retrieval_metrics.csv"
    fieldnames = list(rows[0].keys())
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Also print aggregate stats by quality class
    from collections import defaultdict
    by_class = defaultdict(list)
    for r in rows:
        cls = r["doc_quality_class"]
        if r["evidence_hit_at_10"] not in ("", None):
            try:
                by_class[cls].append(float(r["evidence_hit_at_10"]))
            except (ValueError, TypeError):
                pass

    if by_class:
        print("\n  Evidence Hit@10 by Document Quality Class:")
        for cls, vals in sorted(by_class.items()):
            print(f"    {cls}: mean={mean(vals):.3f} (n={len(vals)})")

    print(f"  Wrote quality vs retrieval: {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Analyze document quality for paper artifacts"
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=Path("data/pdfs"),
        help="Directory containing PDFs",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/outputs/doc_quality"),
        help="Output directory for quality artifacts",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Max pages per PDF to analyze (None = all)",
    )
    parser.add_argument(
        "--pdf-limit",
        type=int,
        default=None,
        help="Max number of PDFs to analyze",
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=None,
        help="Evaluation results directory (for correlation analysis)",
    )
    parser.add_argument(
        "--chunk-lookup",
        type=Path,
        default=None,
        help="Path to chunk_lookup.json (for chunk-to-doc mapping)",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("LocalRAG++ Document Quality Analysis")
    print("=" * 60)

    if not args.pdf_dir.exists():
        print(f"ERROR: PDF directory not found: {args.pdf_dir}")
        sys.exit(1)

    # Step 1: Analyze corpus quality
    print(f"\n[1] Analyzing PDFs in {args.pdf_dir}...")
    all_pages, all_docs = analyze_corpus_quality(
        args.pdf_dir,
        max_pages_per_pdf=args.max_pages,
        pdf_limit=args.pdf_limit,
    )
    print(f"    Analyzed {len(all_pages)} pages across {len(all_docs)} documents")

    # Step 2: Write core outputs
    print(f"\n[2] Writing quality outputs to {args.output_dir}...")
    paths = write_quality_outputs(all_pages, all_docs, args.output_dir)

    # Step 3: Generate paper artifacts
    print(f"\n[3] Generating paper artifacts...")
    generate_page_class_distribution(all_pages, args.output_dir)
    generate_document_quality_summary(all_docs, args.output_dir)
    generate_quality_distribution_plot(all_docs, args.output_dir)

    # Step 4: Correlate with eval if available
    eval_dir = args.eval_dir or Path("data/outputs/eval")
    if eval_dir.exists():
        print(f"\n[4] Correlating with evaluation results in {eval_dir}...")
        correlate_with_eval(all_docs, eval_dir, args.chunk_lookup, args.output_dir)
    else:
        print(f"\n[4] No eval directory found at {eval_dir}, skipping correlation")

    # Summary
    print("\n" + "=" * 60)
    print("Quality Analysis Complete")
    print("=" * 60)
    for name, path in paths.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
