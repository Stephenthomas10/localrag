# LocalRAG++

Layout-aware ingestion for offline PDF-RAG with hybrid retrieval and comprehensive benchmarking.

## Features

- **Layout-Aware PDF Ingestion**: Preserves document structure (headings, tables, lists)
- **Multiple Converters**: Docling, Marker, PyMuPDF with automatic fallback
- **Smart OCR**: Tesseract/PaddleOCR triggered only when needed (confidence-based)
- **Structure-Aware Chunking**: Respects document semantics, not just character counts
- **Hybrid Retrieval**: Dense (FAISS) + Sparse (BM25) with RRF fusion
- **Chunk-Type Reranking**: Boosts tables for numeric queries
- **Comprehensive Benchmarking**: Ablations for chunking, retrieval, and ingestion methods
- **Fully Offline**: Works completely offline after initial model download
- **CPU-Friendly**: No GPU required (optional GPU acceleration)
- **Time-Conscious**: Runtime estimates before every heavy operation

## Quick Start (Windows PowerShell)

### 1. Prerequisites

```powershell
# Python 3.10+ required
python --version

# Install Tesseract OCR (required for scanned PDFs)
choco install tesseract

# Install Poppler (required for PDF-to-image conversion)
choco install poppler
```

### 2. Setup

```powershell
cd repo
.\scripts\setup.ps1
```

This will:
- Create a virtual environment
- Install all dependencies
- Download the embedding model (~130MB)
- Optionally install Docling and Marker

### 3. Add Your Data

```powershell
# Add PDFs to process
Copy-Item your_pdfs\*.pdf data\pdfs\

# Create questions file (optional for evaluation)
# See data/questions/ for format
```

### 4. Run Quick Mode

```powershell
.\scripts\run_quick.ps1
```

Quick mode features:
- **Cache reuse**: Re-running skips already-processed PDFs (instant)
- **Page cap**: Only first 25 pages per PDF (configurable)
- **Hard timeout**: 240s max per PDF
- **Target time**: 3-4 minutes

Options:
```powershell
# Force re-process all PDFs (ignore cache)
.\scripts\run_quick.ps1 -ForceReingest

# Customize limits
.\scripts\run_quick.ps1 -MaxPages 10 -MaxSeconds 120 -PdfLimit 5
```

### 5. Run Full Benchmark

```powershell
.\scripts\run_full.ps1
```

## CLI Commands

Activate the virtual environment first:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Ingest a Single PDF

```powershell
python -m src.main ingest data\pdfs\example.pdf --out data\outputs
```

### Ingest Multiple PDFs

```powershell
python -m src.main ingest-batch data\pdfs --limit 10 --mode auto
```

### Build Search Indices

```powershell
python -m src.main build-index data\outputs\runs --out data\outputs\indices
```

### Run Evaluation

```powershell
python -m src.main eval data\questions\questions.jsonl --k 10 --mode hybrid
```

### Run Ablation Studies

```powershell
python -m src.main ablations data\pdfs data\questions\questions.jsonl
```

### Check System Status

```powershell
python -m src.main info
```

## Configuration

### Default Config (`configs/default.yaml`)

```yaml
ingestion:
  primary_converter: auto  # auto, docling, marker, pymupdf
  ocr:
    engine: tesseract
    dpi: 220

chunking:
  strategy: structure_aware
  max_chunk_chars: 1500

embedding:
  model_name: "BAAI/bge-small-en-v1.5"

retrieval:
  dense_enabled: true
  sparse_enabled: true
  fusion:
    method: rrf
```

### Quick Config (`configs/quick.yaml`)

Optimized for fast validation runs:

```yaml
pipeline:
  cache_reuse: true           # Reuse cached runs

quick:
  max_pages_per_pdf: 25       # Only process first 25 pages
  max_seconds_per_pdf: 240    # Hard timeout per PDF

ingestion:
  docling:
    enable_ocr: false         # Disable to prevent downloads
  ocr:
    enabled: false            # Skip OCR for speed
```

## Question Format

Create `data/questions/questions.jsonl` with one question per line:

```json
{"qid": "q001", "pdf_set": ["doc1.pdf"], "question": "What is the main finding?", "answer": "The main finding is...", "answerable": true, "evidence": [{"pdf": "doc1.pdf", "page": 5}]}
```

## Cache Reuse

Quick mode enables cache reuse by default. When a PDF is processed:
1. A SHA256 hash is computed from file content
2. Results are stored in `run_meta.json` with the hash
3. On subsequent runs, if the hash matches, results are loaded from cache

```powershell
# Clear cache (all runs)
python -m src.main clear-cache --yes

# Clear runs older than 7 days
python -m src.main clear-cache --older-than 7 --yes
```

Full mode (`configs/default.yaml`) has cache disabled by default to ensure complete results.

## Output Structure

```
data/outputs/
├── runs/
│   └── <run_id>/
│       └── <pdf_name>/
│           ├── <pdf>_extracted.md
│           ├── <pdf>_cleaned.md
│           ├── <pdf>_chunks.jsonl
│           ├── <pdf>_manifest.json
│           └── run_meta.json        # Cache metadata (hash, config)
├── indices/
│   ├── faiss_index.faiss
│   ├── faiss_index.meta
│   ├── bm25_index.pkl
│   └── chunk_lookup.json
├── eval/
│   ├── metrics.json
│   ├── per_q_results.jsonl
│   └── latency.csv
└── logs/
    └── <run_id>.log
```

## Metrics

### Retrieval Metrics
- **Precision@k**: Relevant documents in top-k / k
- **Recall@k**: Relevant documents in top-k / total relevant
- **MRR**: Mean Reciprocal Rank

### Answer Metrics
- **Exact Match**: Normalized exact match with gold answer
- **Token F1**: Token-level F1 between prediction and gold
- **Groundedness**: Key phrases from answer appearing in retrieved context

## Ablations

The ablation framework compares:

| Dimension | Options |
|-----------|---------|
| Chunking | Fixed-size vs Structure-aware |
| Retrieval | Dense-only vs Sparse-only vs Hybrid |
| Ingestion | PyMuPDF+Tesseract vs Docling vs Marker |

Results saved to `data/outputs/ablations/ablations.csv`.

## Time Estimates

| Operation | Estimate |
|-----------|----------|
| PDF ingestion (born-digital, 20 pages) | 10-30 sec |
| PDF ingestion with OCR (20 pages) | 60-180 sec |
| Embedding 1,000 chunks | 20-60 sec |
| Evaluation (100 questions) | 10-30 sec |

## Offline Mode

After initial setup, the system works fully offline:

1. Models are cached in `~/.cache/huggingface/`
2. No network calls during inference
3. All dependencies are local

To verify offline mode:
```powershell
# Disconnect from network, then:
python -m src.main info
```

## Troubleshooting

### Tesseract Not Found

```powershell
# Windows
choco install tesseract

# Or download from:
# https://github.com/UB-Mannheim/tesseract/wiki
```

### Poppler Not Found

```powershell
# Windows
choco install poppler

# Or download and add to PATH:
# https://github.com/oschwartz10612/poppler-windows/releases
```

### Out of Memory

- Reduce `embedding.batch_size` in config
- Use `--limit` flag to process fewer PDFs
- Use `configs/quick.yaml` for smaller runs

### Slow Embedding

- Default model (bge-small) is optimized for CPU
- Avoid bge-m3 unless you have GPU or patience

## Development

### Run Tests

```powershell
.\.venv\Scripts\Activate.ps1
pytest tests/ -v
```

### Code Style

```powershell
pip install black ruff
black src/
ruff check src/
```

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Docling   │────▶│  Confidence │────▶│    OCR      │
│   Marker    │     │   Check     │     │ (if needed) │
│   PyMuPDF   │     └─────────────┘     └─────────────┘
└─────────────┘            │                   │
                           ▼                   ▼
                    ┌─────────────┐     ┌─────────────┐
                    │   Cleanup   │◀────│             │
                    │ (headers,   │     │             │
                    │  footers)   │     └─────────────┘
                    └─────────────┘
                           │
                           ▼
                    ┌─────────────┐
                    │  Structure  │
                    │   Chunker   │
                    └─────────────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
        ┌──────────┐ ┌──────────┐ ┌──────────┐
        │  FAISS   │ │   BM25   │ │  Chunk   │
        │  Index   │ │  Index   │ │  Lookup  │
        └──────────┘ └──────────┘ └──────────┘
              │            │
              ▼            ▼
        ┌────────────────────────┐
        │     RRF Fusion         │
        └────────────────────────┘
                    │
                    ▼
        ┌────────────────────────┐
        │   Chunk-Type Rerank    │
        └────────────────────────┘
```

## License

MIT License
