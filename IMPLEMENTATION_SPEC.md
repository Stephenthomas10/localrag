# LocalRAG++ Implementation Specification

**Version:** 1.0
**Date:** January 2026
**Purpose:** Complete architectural reference for external reviewers to propose improvements without reading source code.

---

## Table of Contents

1. [Repository Map & Entry Points](#1-repository-map--entry-points)
2. [Data Flow Overview](#2-data-flow-overview)
3. [PDF Ingestion & Text Extraction](#3-pdf-ingestion--text-extraction)
4. [Cleaning & Normalization](#4-cleaning--normalization)
5. [Chunking](#5-chunking)
6. [Embeddings & Vector Index](#6-embeddings--vector-index)
7. [Sparse Retrieval (BM25)](#7-sparse-retrieval-bm25)
8. [Hybrid Retrieval & RRF Fusion](#8-hybrid-retrieval--rrf-fusion)
9. [Reranking](#9-reranking)
10. [Generation (LLM)](#10-generation-llm)
11. [Evaluation Harness](#11-evaluation-harness)
12. [Performance & Latency Logging](#12-performance--latency-logging)
13. [Output Artifacts](#13-output-artifacts)
14. [Security & Privacy](#14-security--privacy)
15. [Known Limits, Bugs & TODOs](#15-known-limits-bugs--todos)
16. [Gap Analysis & Improvement Recommendations](#16-gap-analysis--improvement-recommendations)

---

## 1. Repository Map & Entry Points

### Directory Structure

```
repo/
├── src/
│   ├── main.py                    # CLI entry point (Typer)
│   ├── ingestion/
│   │   ├── pipeline.py            # Orchestration & batch processing
│   │   ├── docling_ingest.py      # Docling PDF converter
│   │   ├── marker_ingest.py       # Marker PDF converter + PyMuPDF fallback
│   │   ├── structure_chunker.py   # Structure-aware chunking
│   │   ├── cleanup.py             # Text normalization
│   │   └── cache.py               # SHA256-based run caching
│   ├── retrieval/
│   │   ├── faiss_index.py         # Dense retrieval (FAISS)
│   │   ├── bm25_index.py          # Sparse retrieval (BM25Okapi)
│   │   ├── fusion_rrf.py          # Hybrid RRF fusion
│   │   └── rerank.py              # CrossEncoder + heuristic reranking
│   └── eval/
│       ├── evaluate.py            # Evaluation harness
│       ├── metrics.py             # P@k, R@k, MRR, evidence_hit@k
│       ├── question_schema.py     # Question/Evidence Pydantic models
│       └── latency.py             # LatencyTracker for timing
├── configs/
│   ├── default.yaml               # Full benchmark configuration
│   └── quick.yaml                 # Fast validation configuration
├── tests/                         # pytest test suite
├── scripts/                       # CI/analysis scripts
└── data/
    ├── pdfs/                      # Input PDFs
    ├── outputs/                   # Run outputs
    └── questions/                 # Evaluation question sets
```

### CLI Commands (src/main.py)

| Command | Purpose | Key Parameters |
|---------|---------|----------------|
| `ingest` | Process single PDF | `--pdf`, `--output-dir`, `--converter` |
| `ingest-batch` | Process multiple PDFs | `--input-dir`, `--output-dir` |
| `build-index` | Build FAISS+BM25 indices | `--chunks-dir`, `--output-dir` |
| `eval` | Run evaluation benchmark | `--questions`, `--index-dir`, `--retrieval-mode` |
| `quick` | End-to-end quick validation | `--retrieval-mode`, `--rerank`, `--rerank-candidates` |
| `ablations` | Run ablation experiments | `--config` |
| `generate-questions` | Generate sample questions | `--output` |
| `info` | Show system info | (none) |

### Configuration Profiles

**default.yaml (Full Mode):**
- `cache_reuse: false` - Always reprocess for reproducibility
- `max_pages_per_pdf: 25` - Page limit per PDF
- `max_seconds_per_pdf: 240` - Timeout per PDF
- `benchmark.pdf_limit: 50`, `question_limit: 400`

**quick.yaml (Quick Mode):**
- `cache_reuse: true` - Reuse cached runs
- `benchmark.pdf_limit: 3`, `question_limit: 20`
- `retrieval.top_k: 5` - Fewer results

---

## 2. Data Flow Overview

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌────────────┐
│  PDF Files  │───▶│  Ingestion   │───▶│  Chunking   │───▶│  Indexing  │
└─────────────┘    │  (Docling/   │    │  (Structure │    │  (FAISS +  │
                   │   Marker)    │    │   Aware)    │    │   BM25)    │
                   └──────────────┘    └─────────────┘    └────────────┘
                         │                   │                   │
                         ▼                   ▼                   ▼
                   ┌──────────────┐    ┌─────────────┐    ┌────────────┐
                   │   Cleanup    │    │   Chunks    │    │   Index    │
                   │   (Headers,  │    │   JSONL     │    │   Files    │
                   │   Dehyphen)  │    │             │    │            │
                   └──────────────┘    └─────────────┘    └────────────┘
                                                                │
                                                                ▼
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌────────────┐
│   Query     │───▶│  Retrieval   │───▶│   Rerank    │───▶│  Results   │
│             │    │  (Hybrid/    │    │  (Cross-    │    │            │
│             │    │   Dense/     │    │   Encoder)  │    │            │
│             │    │   Sparse)    │    │             │    │            │
└─────────────┘    └──────────────┘    └─────────────┘    └────────────┘
```

### Key Data Structures

**Chunk (Pydantic Model):**
```python
class Chunk(BaseModel):
    chunk_id: str           # Format: {pdf_stem}_{uuid8}
    source_pdf: str         # Original PDF filename
    page_span: list[int]    # Pages covered by this chunk
    section_path: list[str] # Hierarchy: ["Chapter 1", "Section 1.1"]
    chunk_type: str         # "paragraph", "table", "heading", "list"
    text: str               # Chunk content
```

**Evidence (Pydantic Model):**
```python
class Evidence(BaseModel):
    pdf: str                # PDF filename
    page: Optional[int]     # Page number (1-indexed)
    span: Optional[str]     # Expected text span
    chunk_id: Optional[str] # Reference to chunk
```

**Question (Pydantic Model):**
```python
class Question(BaseModel):
    qid: str                    # Unique question ID
    pdf_set: list[str]          # Relevant PDFs
    question: str               # Question text
    answer: str                 # Gold answer
    answerable: bool            # Whether answerable from corpus
    evidence: list[Evidence]    # Gold evidence references
    category: str               # "factual", "table", "reasoning"
    difficulty: str             # "easy", "medium", "hard"
```

---

## 3. PDF Ingestion & Text Extraction

### Converter Priority Chain

1. **Docling** (primary, structure-preserving)
2. **Marker** (fallback, math-heavy documents)
3. **PyMuPDF** (emergency fallback, text-only)

### Docling Ingestion (src/ingestion/docling_ingest.py)

**Function:** `docling_convert(pdf_path, output_dir, enable_ocr=False)`

**Capabilities:**
- Preserves reading order
- Extracts table structures as markdown
- Maintains heading hierarchy
- Tracks page boundaries

**Configuration:**
```python
PdfPipelineOptions:
    do_ocr: bool = False        # Disabled by default for offline use
    do_table_structure: bool = True
```

**Output:**
- Markdown text with structure
- JSON structure (pages, tables, headings)
- `DoclingMeta` dataclass with timing/stats

**OCR Model Cache Detection:**
Checks `~/.cache/docling`, `~/.cache/huggingface`, `~/.EasyOCR` for cached models (>10MB indicates cached).

**Time Estimation:**
- Base: 15 sec/page
- Cold start penalty: 120s (first run)
- Rolling average updated after each conversion

### Marker Ingestion (src/ingestion/marker_ingest.py)

**Function:** `marker_convert(pdf_path, output_dir, max_pages=None)`

**Capabilities:**
- Excels at math-heavy documents (LaTeX)
- Complex layouts
- Scientific papers

**Output:**
- Markdown text
- JSON structure
- `MarkerMeta` with equations count

**PyMuPDF Fallback:**
`marker_convert_simple()` - basic text extraction when Marker unavailable.

### Pipeline Orchestration (src/ingestion/pipeline.py)

**Dataclass:** `PipelineConfig`
```python
@dataclass
class PipelineConfig:
    primary_converter: str = "auto"  # "docling", "marker", "auto"
    fallback_converter: str = "marker"
    quick_mode: bool = False
    max_pages_per_pdf: int = 25
    max_seconds_per_pdf: int = 240
    cache_reuse: bool = True
    chunking_strategy: str = "structure_aware"
    max_chunk_chars: int = 1500
    min_chunk_chars: int = 100
    overlap_chars: int = 150
```

**Functions:**
- `ingest_pdf(pdf_path, output_dir, config)` - Single PDF
- `ingest_batch(pdf_dir, output_dir, config)` - Directory of PDFs

**Stage Pipeline:**
1. Cache check (SHA256 hash lookup)
2. PDF conversion (Docling → Marker → PyMuPDF)
3. Text cleanup
4. Structure-aware chunking
5. Chunk JSONL output
6. Run metadata save

### Caching (src/ingestion/cache.py)

**Hash Function:** SHA256 of file content (1MB chunks)

**Cache Lookup:**
```python
get_cached_run_for_pdf(pdf_path, runs_dir, required_pages=None)
```
Returns cached run folder if:
- `pdf_sha256` matches
- `pages_processed >= required_pages` (if specified)

**Run Metadata (run_meta.json):**
```json
{
    "pdf_filename": "document.pdf",
    "pdf_sha256": "abc123...",
    "created_at": "2026-01-15T10:30:00",
    "engine": "docling",
    "page_count": 50,
    "pages_processed": 25,
    "success": true
}
```

---

## 4. Cleaning & Normalization

### Cleanup Pipeline (src/ingestion/cleanup.py)

**Function:** `cleanup_text(text, page_boundaries, ...)`

**Steps:**
1. **Table Detection** - Find markdown table ranges (`|` patterns)
2. **Header/Footer Removal** - Remove lines appearing >50% of pages
3. **Page Number Removal** - Patterns: `^\d{1,4}$`, `Page X`, `X of Y`
4. **Dehyphenation** - Rejoin `exam-\nple` → `example`
5. **Whitespace Normalization** - Collapse multiple spaces/blank lines

**Configuration:**
```yaml
cleanup:
    remove_headers_footers: true
    remove_page_numbers: true
    dehyphenate: true
    normalize_whitespace: true
    min_header_frequency: 0.5
```

**Guardrails:**
- Never remove >40% of non-empty lines
- If all content would be deleted, fallback to minimal normalization
- Tables are protected from aggressive cleanup

**Header Detection Heuristics:**
- Short, all-caps lines (≤60 chars)
- Contains "Page X" pattern
- Contains "confidential", "proprietary", "copyright"

**Page Number Patterns:**
```python
[
    r'^\d{1,4}$',                      # Just a number
    r'^[-–—]\s*\d{1,4}\s*[-–—]$',      # - 1 -
    r'^[\[\(]\s*\d{1,4}\s*[\]\)]$',    # [1] or (1)
    r'^page\s+\d{1,4}$',               # Page 1
    r'^\d{1,4}\s+of\s+\d{1,4}$',       # 1 of 10
]
```

---

## 5. Chunking

### Structure-Aware Chunker (src/ingestion/structure_chunker.py)

**Configuration:**
```python
@dataclass
class ChunkingConfig:
    strategy: str = "structure_aware"  # or "fixed_size"
    max_chunk_chars: int = 1500
    min_chunk_chars: int = 100
    overlap_chars: int = 150
    preserve_tables: bool = True
    preserve_headings: bool = True
    table_max_rows_per_chunk: int = 20
```

**Chunking Strategies:**

1. **structure_aware** (default):
   - Respects document structure (headings, paragraphs, tables)
   - Tables kept intact up to `table_max_rows_per_chunk`
   - Headings included with their content
   - Section paths tracked through hierarchy

2. **fixed_size**:
   - Simple character-based splitting
   - Configurable overlap
   - No structure awareness

**Chunk ID Generation:**
```python
chunk_id = f"{pdf_stem}_{uuid.uuid4().hex[:8]}"
```

**Content Type Detection:**
- `table`: Contains `|` with table separator pattern
- `heading`: Starts with `#`
- `list`: Starts with `-`, `*`, or numbered
- `paragraph`: Default

**Section Path Tracking:**
Maintains stack of heading levels to build hierarchy:
```python
section_path = ["Chapter 1", "Section 1.1", "Subsection 1.1.1"]
```

**Output Format (JSONL):**
```json
{"chunk_id": "doc_abc12345", "source_pdf": "doc.pdf", "page_span": [1, 2],
 "section_path": ["Introduction"], "chunk_type": "paragraph", "text": "..."}
```

---

## 6. Embeddings & Vector Index

### FAISS Index (src/retrieval/faiss_index.py)

**Configuration:**
```python
@dataclass
class FAISSConfig:
    model_name: str = "BAAI/bge-small-en-v1.5"  # 384 dimensions
    index_type: str = "Flat"  # Flat, IVF, HNSW
    batch_size: int = 32
    normalize: bool = True
    nprobe: int = 10  # IVF search parameter
```

**Model Details:**
- **BAAI/bge-small-en-v1.5**: 384-dim, ~50MB, fast
- Alternative: BAAI/bge-m3 (multilingual, ~2GB)

**Index Types:**
- `Flat` (IndexFlatIP): Exact search, inner product
- `IVF`: Inverted file index for larger corpora
- `HNSW`: Hierarchical navigable small world graphs

**API:**

```python
class FAISSIndex:
    def build(chunks: list[dict]) -> None
    def search(query: str, top_k: int = 10) -> list[SearchResult]
    def save(path: Path) -> None
    def load(path: Path) -> None
```

**SearchResult:**
```python
@dataclass
class SearchResult:
    chunk_id: str
    score: float      # Cosine similarity (normalized)
    rank: int         # 1-indexed rank
```

**Index Files:**
- `faiss_index.bin` - FAISS binary index
- `chunk_ids.json` - ID mapping
- `faiss_meta.json` - Configuration snapshot

**Embedding Process:**
1. Load SentenceTransformer model
2. Batch encode chunks (batch_size=32)
3. L2 normalize if configured
4. Build FAISS index

---

## 7. Sparse Retrieval (BM25)

### BM25 Index (src/retrieval/bm25_index.py)

**Configuration:**
```python
@dataclass
class BM25Config:
    k1: float = 1.5   # Term frequency saturation
    b: float = 0.75   # Document length normalization
```

**Implementation:** Uses `rank_bm25.BM25Okapi`

**Tokenization:**
```python
def tokenize(text: str) -> list[str]:
    # Lowercase, remove punctuation, split on whitespace
    return re.sub(r'[^\w\s]', ' ', text.lower()).split()
```

**API:**

```python
class BM25Index:
    def build(chunks: list[dict]) -> None
    def search(query: str, top_k: int = 10) -> list[SearchResult]
    def save(path: Path) -> None
    def load(path: Path) -> None
```

**Index Files:**
- `bm25_index.pkl` - Pickled BM25Okapi object
- `bm25_corpus.json` - Tokenized corpus
- `bm25_meta.json` - Configuration

**Search Process:**
1. Tokenize query
2. Get BM25 scores for all documents
3. Sort by score descending
4. Return top-k with ranks

---

## 8. Hybrid Retrieval & RRF Fusion

### RRF Fusion (src/retrieval/fusion_rrf.py)

**Constants:**
```python
RRF_K = 60              # Smoothing constant
RRF_CANDIDATES = 60     # Candidates per retriever
```

**RRF Formula:**
```
rrf_score = Σ (weight / (k + rank))
```

**Function:** `rrf_fusion(dense_results, sparse_results, k=60, dense_weight=0.5, sparse_weight=0.5, top_k=10)`

**FusionResult:**
```python
@dataclass
class FusionResult:
    chunk_id: str
    rrf_score: float
    dense_score: float
    dense_rank: int
    sparse_score: float
    sparse_rank: int
    final_rank: int
```

### HybridRetriever Class

```python
class HybridRetriever:
    def __init__(faiss_index, bm25_index, rrf_k=60, rrf_candidates=60,
                 dense_weight=0.5, sparse_weight=0.5)

    def search(query: str, top_k: int = 10, mode: str = "hybrid") -> list[FusionResult]
```

**Modes:**
- `hybrid`: RRF fusion of dense + sparse
- `dense`: FAISS only
- `sparse`: BM25 only

**Fallback Logic:**
- If dense returns empty → use sparse only
- If sparse returns empty → use dense only
- If both empty → return empty list

**Tie-Breaking:**
Sort by `(-rrf_score, chunk_id)` for stable ordering.

---

## 9. Reranking

### CrossEncoder Reranking (src/retrieval/rerank.py)

**Default Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2`

**Configuration:**
```python
DEFAULT_RERANK_CANDIDATES = 80
DEFAULT_RERANK_BATCH_SIZE = 16
DEFAULT_RERANK_MAX_CHARS = 512  # Text truncation
```

**Function:**
```python
cross_encoder_rerank(
    query: str,
    candidates: list[dict],  # chunk_id, text, score, rank
    top_k: int = 10,
    model_name: str = DEFAULT_RERANK_MODEL,
    batch_size: int = 16,
    max_chars: int = 512,
) -> list[CrossEncoderResult]
```

**CrossEncoderResult:**
```python
@dataclass
class CrossEncoderResult:
    chunk_id: str
    text: str
    original_score: float
    original_rank: int
    rerank_score: float
    final_rank: int
```

**Model Loading:**
- Uses `@lru_cache(maxsize=1)` for singleton pattern
- Graceful fallback if model unavailable

### Heuristic Reranking

**Query Intent Detection:**
```python
NUMERIC_PATTERNS = [
    r'\btable\b', r'\bvalue\b', r'\bnumber\b',
    r'\bsum\b', r'\btotal\b', r'\baverage\b',
    r'\bpercent\b', r'\bhow many\b', r'\bhow much\b'
]
```

**Table Boosting:**
For numeric queries, tables receive `boost_factor=1.3`

**RerankedResult:**
```python
@dataclass
class RerankedResult:
    chunk_id: str
    original_score: float
    original_rank: int
    boost_factor: float
    final_score: float
    final_rank: int
    chunk_type: str
    boost_reason: str
```

---

## 10. Generation (LLM)

**Current Status:** NOT IMPLEMENTED

The system is retrieval-only. The `eval_mode` is always `"retrieval"`.

**Design Notes:**
- EvalConfig has placeholder for future `eval_mode="generation"`
- No LLM API integration exists
- Groundedness metric was renamed to `evidence_hit@k` to clarify retrieval-only semantics

**Future Integration Points:**
- Add `generation.py` module
- Support local models (llama.cpp, Ollama)
- Support API models (OpenAI, Anthropic)
- Add answer generation metrics (ROUGE, BLEU)

---

## 11. Evaluation Harness

### Evaluation Configuration (src/eval/evaluate.py)

```python
@dataclass
class EvalConfig:
    k_values: list[int] = [1, 3, 5, 10]
    compute_groundedness: bool = True      # Actually computes evidence_hit
    retrieval_mode: str = "hybrid"         # dense, sparse, hybrid
    save_per_question: bool = True
    verbose: bool = True
    eval_mode: str = "retrieval"           # Always retrieval-only
    # CrossEncoder reranking
    rerank: bool = False
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 80
    rerank_batch_size: int = 16
    rerank_max_chars: int = 512
```

### Metrics (src/eval/metrics.py)

**Retrieval Metrics:**

| Metric | Formula | Description |
|--------|---------|-------------|
| Precision@k | `\|relevant ∩ top-k\| / k` | Fraction of top-k that are relevant |
| Recall@k | `\|relevant ∩ top-k\| / \|relevant\|` | Fraction of relevant found in top-k |
| MRR | `1 / rank_of_first_relevant` | Mean Reciprocal Rank |
| evidence_hit@k | `1.0 if any(gold ∈ top-k) else 0.0` | Binary: any gold chunk retrieved? |

**MetricResult:**
```python
@dataclass
class MetricResult:
    name: str       # e.g., "precision@5"
    value: float    # Metric value
    details: dict   # Additional info
```

**Gold ID Matching:**
```python
def get_relevant_chunk_ids(question, chunk_lookup, match_by_page=True) -> set[str]
```
Matches chunks by:
1. PDF filename
2. Page overlap (if evidence.page specified)
3. Text span containment (if evidence.span specified)

### Question Schema (src/eval/question_schema.py)

**Load Questions:**
```python
def load_questions(path: Path) -> QuestionSet
```
Reads JSONL format, one question per line.

**Question Validation:**
```python
def validate_question(q: Question) -> list[str]  # Returns issues
```

### Evaluation Flow

```python
def run_evaluation(questions, retriever, chunk_lookup, config, output_dir, cold_start) -> EvalResult
```

1. Initialize LatencyTracker
2. For each question:
   - Retrieve candidates (fetch_k = max(k_values) or rerank_candidates)
   - Apply CrossEncoder rerank if enabled
   - Compute P@k, R@k, MRR, evidence_hit@k
   - Record per-question timing
3. Aggregate metrics
4. Compute latency statistics
5. Print summary table
6. Save results to files

### Result Dataclasses

```python
@dataclass
class QuestionResult:
    qid: str
    question: str
    retrieved_ids: list[str]
    retrieved_texts: list[str]
    metrics: dict
    retrieval_time_ms: float
    rerank_time_ms: float
    total_time_ms: float

@dataclass
class ColdStartTiming:
    index_load_time_ms: float
    embed_model_load_time_ms: float
    rerank_model_load_time_ms: float
    @property
    def total_ms(self) -> float

@dataclass
class EvalResult:
    config: EvalConfig
    aggregated: AggregatedMetrics
    per_question: list[QuestionResult]
    cold_start: ColdStartTiming
    eval_loop_time_ms: float
    latency_stats: dict
```

---

## 12. Performance & Latency Logging

### LatencyTracker (src/eval/latency.py)

**Usage:**
```python
tracker = LatencyTracker()
with tracker.track("retrieval", {"qid": "q1"}):
    results = retriever.search(query)
stats = tracker.get_stats()
```

**LatencyStats:**
```python
@dataclass
class LatencyStats:
    operation: str
    count: int
    mean_ms: float
    median_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    p95_ms: float
    p99_ms: float
```

**Operations Tracked:**
- `retrieval` - Hybrid/dense/sparse search time
- `rerank` - CrossEncoder reranking time
- `per_question_total` - End-to-end per-question time

### Cold Start vs Warm Latency

**Cold Start (one-time costs):**
- `index_load_time_ms` - Loading FAISS/BM25 indices
- `embed_model_load_time_ms` - Loading SentenceTransformer
- `rerank_model_load_time_ms` - Loading CrossEncoder

**Warm Latency (per-query):**
- Mean/median/p95/p99 from LatencyStats

**Timing Invariant:**
```
total_time_ms = cold_start_total_ms + eval_loop_time_ms
```

---

## 13. Output Artifacts

### Per-Run Outputs

**Directory Structure:**
```
data/outputs/{run_id}/
├── {pdf_stem}/
│   ├── {pdf_stem}_chunks.jsonl     # Chunk data
│   ├── {pdf_stem}_docling.md       # Converted markdown
│   ├── {pdf_stem}_docling.json     # Structure JSON
│   └── run_meta.json               # Run metadata
├── faiss_index/
│   ├── faiss_index.bin
│   ├── chunk_ids.json
│   └── faiss_meta.json
├── bm25_index/
│   ├── bm25_index.pkl
│   └── bm25_meta.json
└── eval_{config}/
    ├── metrics.json                # Aggregated metrics
    ├── per_q_results.jsonl         # Per-question results
    └── latency.csv                 # Detailed timing
```

### metrics.json Format

```json
{
    "eval_mode": "retrieval",
    "retrieval_mode": "hybrid",
    "rerank_enabled": true,
    "rerank_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "rerank_candidates": 40,
    "k_values": [1, 3, 5, 10],
    "precision_at_k": {"1": 0.789, "3": 0.769, "5": 0.763, "10": 0.752},
    "recall_at_k": {"1": 0.191, "3": 0.219, "5": 0.245, "10": 0.307},
    "mrr": 0.795,
    "evidence_hit@10": 0.982,
    "total_questions": 114,
    "index_load_time_ms": 213.5,
    "embed_model_load_time_ms": 25834.3,
    "rerank_model_load_time_ms": 3901.6,
    "cold_start_total_time_ms": 29949.4,
    "eval_loop_time_ms": 179258.9,
    "total_time_ms": 209208.3,
    "total_time_s": 209.2,
    "latency_stats": {
        "retrieval": {"mean_ms": 48.8, "p95_ms": 57.9},
        "rerank": {"mean_ms": 1521.5, "p95_ms": 2370.1},
        "per_question_total": {"mean_ms": 1572.0, "p95_ms": 2424.6}
    }
}
```

### per_q_results.jsonl Format

```json
{"eval_mode": "retrieval", "retrieval_mode": "hybrid", "rerank_enabled": true,
 "qid": "q001", "question": "What is...", "retrieved_ids": ["chunk_abc", "chunk_def"],
 "metrics": {"precision@1": 1.0, "recall@10": 0.5, "mrr": 1.0, "evidence_hit@10": 1.0},
 "retrieval_time_ms": 45.2, "rerank_time_ms": 1450.3, "total_time_ms": 1500.1}
```

### paper_table.csv Format

```csv
short,P@1,R@10,evidence_hit@10,warm_mean_ms,cold_start_ms,rerank
dense,0.754,0.295,0.929,28.9,15695,False
sparse,0.754,0.292,0.973,6.2,16307,False
hybrid,0.754,0.298,0.929,34.0,15087,False
rerank_c20,0.789,0.307,0.973,901.0,20711,True
rerank_c40,0.789,0.307,0.982,1572.0,29949,True
```

---

## 14. Security & Privacy

### Offline Operation

**Design Principle:** Complete air-gap capability

**Offline Features:**
- All models (embedding, reranking) run locally
- No network calls during inference
- Cache models on first download

**Configuration:**
```yaml
offline_mode: true
ingestion.docling.enable_ocr: false  # Prevents model downloads
```

### Data Handling

**No External Data Transmission:**
- PDF content never leaves local machine
- No telemetry or logging to external services

**File Access:**
- Reads only from specified input directories
- Writes only to specified output directories

### Sensitive Content

**No Automatic Filtering:**
- System processes all PDF content as-is
- No PII detection/redaction
- No content moderation

**User Responsibility:**
- Sanitize inputs before processing
- Handle sensitive outputs appropriately

---

## 15. Known Limits, Bugs & TODOs

### Current Limitations

| Limitation | Impact | Workaround |
|------------|--------|------------|
| No GPU acceleration | Slow embedding/reranking on large corpora | Reduce batch size, limit PDFs |
| Single-threaded ingestion | Sequential PDF processing | Pre-process in batches |
| No incremental indexing | Must rebuild full index on changes | Use caching |
| Fixed chunk size | May split tables awkwardly | Adjust max_chunk_chars |
| English-only BM25 | Poor sparse retrieval for other languages | Use dense-only mode |
| No answer generation | Retrieval-only evaluation | Manual LLM integration |

### Known Bugs

1. **Docling timeout handling**: Large PDFs may exceed `max_seconds_per_pdf` without graceful termination
2. **BM25 pickle compatibility**: Index files may not load across Python versions
3. **Memory usage**: Large FAISS indices load entirely into RAM

### TODOs in Codebase

```python
# TODO: Add IVF index support for large corpora
# TODO: Implement async batch processing
# TODO: Add multilingual tokenization for BM25
# TODO: Support incremental index updates
# TODO: Add answer generation mode
```

---

## 16. Gap Analysis & Improvement Recommendations

### Architecture Improvements

1. **GPU Acceleration**
   - Add CUDA support for SentenceTransformers
   - Use faiss-gpu for index building/search
   - Batch CrossEncoder inference on GPU

2. **Incremental Indexing**
   - Track chunk hashes in index metadata
   - Support add/remove operations
   - Avoid full rebuilds

3. **Async Pipeline**
   - Parallelize PDF ingestion (ProcessPoolExecutor)
   - Async embedding batches
   - Stream results during evaluation

4. **Index Scalability**
   - Add FAISS IVF/HNSW for >100k chunks
   - Implement product quantization (PQ) for memory reduction
   - Add on-disk index support

### Retrieval Improvements

5. **Query Expansion**
   - Add pseudo-relevance feedback (PRF)
   - HyDE (Hypothetical Document Embeddings)
   - Query rewriting with small LLM

6. **Better BM25**
   - Implement BM25+ or BM25L variants
   - Add stemming/lemmatization
   - Support multi-field search (title, section, body)

7. **Learned Sparse Retrieval**
   - Replace BM25 with SPLADE
   - Add ColBERT for late interaction

8. **Reciprocal Rank Fusion Variants**
   - Implement Convex Combination Fusion
   - Add score normalization options
   - Dynamic weight learning

### Reranking Improvements

9. **Better Reranker Models**
   - Test ms-marco-MiniLM-L-12-v2 (larger)
   - Try BGE-reranker models
   - Evaluate Cohere rerank API (when online)

10. **Two-Stage Reranking**
    - Fast first-stage (bi-encoder score)
    - Expensive second-stage (cross-encoder) on top-N

11. **Listwise Reranking**
    - Instead of pointwise scoring, use listwise loss
    - Consider RankT5 or similar

### Evaluation Improvements

12. **More Metrics**
    - NDCG@k (normalized DCG)
    - MAP (Mean Average Precision)
    - Success@k (at least one relevant in top-k) - already have as evidence_hit

13. **Statistical Significance**
    - Add bootstrap confidence intervals
    - Paired t-tests between configurations
    - Effect size reporting (Cohen's d)

14. **Error Analysis**
    - Per-category breakdown (factual vs table vs reasoning)
    - Failure case logging
    - Retrieval miss analysis

### Ingestion Improvements

15. **Better PDF Parsing**
    - Add PDFPlumber as another fallback
    - Implement layout analysis for two-column PDFs
    - Better figure/diagram handling

16. **Smarter Chunking**
    - Sentence-boundary aware splitting
    - Semantic chunking (embed + cluster)
    - Sliding window with stride

17. **Table Extraction**
    - Dedicated table parser (Camelot, Tabula)
    - Structured JSON for tables
    - Cell-level retrieval

### Answer Generation (New Feature)

18. **Local LLM Integration**
    - llama.cpp backend
    - Ollama integration
    - HuggingFace transformers

19. **RAG Prompting**
    - Implement basic RAG prompt template
    - Citation generation
    - Confidence calibration

20. **Answer Metrics**
    - ROUGE-L, BLEU
    - BERTScore
    - Factual consistency checking

### Infrastructure Improvements

21. **Configuration Management**
    - Hydra or OmegaConf for hierarchical configs
    - CLI override support
    - Config validation schemas

22. **Logging & Monitoring**
    - Structured logging (JSON)
    - Prometheus metrics export
    - Run comparison dashboard

23. **Testing**
    - Increase unit test coverage (>80%)
    - Add integration tests
    - Regression test suite for metrics

24. **Documentation**
    - API documentation (Sphinx/mkdocs)
    - Architecture diagrams
    - Deployment guide

### Performance Optimizations

25. **Embedding Cache**
    - Cache embeddings by chunk hash
    - Avoid re-embedding unchanged chunks

26. **Memory Optimization**
    - Streaming chunk loading
    - Memory-mapped FAISS indices
    - Lazy model loading

27. **Batching Improvements**
    - Dynamic batch sizing based on memory
    - Optimal batch size auto-detection

### Robustness Improvements

28. **Error Handling**
    - Retry logic for transient failures
    - Graceful degradation on partial failures
    - Better exception messages

29. **Input Validation**
    - PDF corruption detection
    - Question format validation
    - Config schema validation

30. **Reproducibility**
    - Lock random seeds
    - Version all dependencies
    - Deterministic tie-breaking everywhere

---

## Appendix: Benchmark Results Summary

From `paper_table.csv` (114 questions, rerank_c40 configuration):

| Configuration | P@1 | R@10 | evidence_hit@10 | Warm Latency (ms) | Cold Start (s) |
|---------------|-----|------|-----------------|-------------------|----------------|
| Dense only | 0.754 | 0.295 | 0.930 | 28.9 | 15.7 |
| Sparse only | 0.754 | 0.292 | 0.974 | 6.2 | 16.3 |
| Hybrid (RRF) | 0.754 | 0.298 | 0.930 | 34.0 | 15.1 |
| +Rerank (c=20) | 0.789 | 0.308 | 0.974 | 901.0 | 20.7 |
| +Rerank (c=40) | 0.789 | 0.307 | 0.982 | 1572.0 | 29.9 |

**Key Findings:**
- Reranking improves P@1 by 3.5 percentage points
- evidence_hit@10 reaches 98.2% with reranking
- Cold start dominated by embedding model load (~26s)
- Warm latency increases linearly with rerank candidates

---

*End of Implementation Specification*
