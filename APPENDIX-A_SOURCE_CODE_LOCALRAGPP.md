# APPENDIX -A  SOURCE CODE (LocalRAG++)

**LocalRAG++: Systematic Evaluation of Hybrid Retrieval and Cross-Encoder Reranking for Privacy-Preserving Offline RAG**

This appendix contains the key implementation source code for the LocalRAG++ system. Code is organized into logical cells corresponding to pipeline modules.

---

## Cell 1 — Environment, Imports, and Constants

Core constants and configuration parameters used across the system.

```python
# src/retrieval/fusion_rrf.py - RRF Constants
RRF_K = 60                  # RRF smoothing constant
RRF_CANDIDATES = 60         # Candidates to fetch from each retriever

# src/retrieval/rerank.py - Reranking Constants
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANK_CANDIDATES = 80
DEFAULT_RERANK_BATCH_SIZE = 16
DEFAULT_RERANK_MAX_CHARS = 512
DEFAULT_RERANK_SKIP_MARGIN = 0.15   # Skip rerank if score margin exceeds this
DEFAULT_TWO_STAGE_TOP_N = 20        # Candidates for second stage (cross-encoder)

# src/ingestion/pipeline.py - Pipeline Configuration
@dataclass
class PipelineConfig:
    """Configuration for the ingestion pipeline."""
    primary_converter: str = "auto"     # auto, docling, marker, pymupdf
    fallback_converter: str = "marker"
    docling_enable_ocr: bool = False    # Disable for offline operation
    ocr_enabled: bool = False
    ocr_engine: str = "tesseract"
    ocr_dpi: int = 220
    confidence_threshold: float = 0.55
    remove_headers_footers: bool = True
    remove_page_numbers: bool = True
    dehyphenate: bool = True
    chunking_strategy: str = "structure_aware"
    max_chunk_chars: int = 1500
    min_chunk_chars: int = 100
    overlap_chars: int = 150
    cache_reuse: bool = False
    quick_mode: bool = False
    quick_max_pages_per_pdf: int = 25
    quick_max_seconds_per_pdf: int = 240

# src/eval/evaluate.py - Evaluation Configuration
@dataclass
class EvalConfig:
    """Configuration for evaluation."""
    k_values: list[int] = field(default_factory=lambda: [1, 3, 5, 10])
    compute_groundedness: bool = True
    retrieval_mode: str = "hybrid"      # hybrid, dense, sparse
    eval_mode: str = "retrieval"        # retrieval-only, no LLM
    rerank: bool = False
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 80
    rerank_skip_when_confident: bool = True
    rerank_skip_margin: float = 0.15
    rerank_two_stage: bool = True
    rerank_two_stage_top_n: int = 20
    rerank_prefer_text_rerank: bool = True
```

---

## Cell 2 — Data Ingestion and Chunking

Structure-aware document chunking that preserves tables, headings, and section hierarchy.

```python
# src/ingestion/structure_chunker.py

class ChunkType(str, Enum):
    """Type of content chunk."""
    PARAGRAPH = "paragraph"
    HEADING = "heading"
    TABLE = "table"
    LIST = "list"
    CAPTION = "caption"
    CODE = "code"
    MIXED = "mixed"


def _normalize_text_for_hash(text: str) -> str:
    """Normalize text for deterministic hashing."""
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def generate_chunk_id(
    pdf_stem: str,
    pdf_sha256: Optional[str],
    page_span: list[int],
    section_path: list[str],
    text: str,
) -> str:
    """Generate a deterministic chunk ID from stable fields.

    ID format: {pdf_stem}_{sha1_hash[:12]}
    """
    parts = []
    if pdf_sha256:
        parts.append(f"pdf:{pdf_sha256}")
    else:
        parts.append(f"stem:{pdf_stem}")
    sorted_pages = sorted(page_span) if page_span else []
    parts.append(f"pages:{','.join(map(str, sorted_pages))}")
    parts.append(f"section:{'/'.join(section_path)}")
    text_norm = _normalize_text_for_hash(text)
    parts.append(f"text:{text_norm}")
    hash_input = '\n'.join(parts).encode('utf-8')
    hash_digest = hashlib.sha1(hash_input).hexdigest()[:12]
    return f"{pdf_stem}_{hash_digest}"


class Chunk(BaseModel):
    """A document chunk with metadata."""
    chunk_id: str
    source_pdf: str
    page_span: list[int] = []
    section_path: list[str] = []
    chunk_type: ChunkType = ChunkType.PARAGRAPH
    text: str
    char_len: int = 0
    pdf_sha256: Optional[str] = None
    text_rerank: Optional[str] = None  # Enhanced text for reranking


@dataclass
class ChunkingConfig:
    """Configuration for chunking behavior."""
    max_chunk_chars: int = 1500
    min_chunk_chars: int = 100
    overlap_chars: int = 150
    preserve_tables: bool = True
    preserve_headings: bool = True
    table_max_rows_per_chunk: int = 20
    strategy: str = "structure_aware"
    pdf_sha256: Optional[str] = None
    generate_rerank_text: bool = True


def chunk_document(
    text: str,
    source_pdf: str,
    config: Optional[ChunkingConfig] = None,
    page_boundaries: Optional[list[int]] = None,
) -> tuple[list[Chunk], ChunkingStats]:
    """Chunk a document using structure-aware or fixed-size strategy."""
    if config is None:
        config = ChunkingConfig()

    if config.strategy == "fixed_size":
        chunks = _fixed_size_chunk(text, source_pdf, config)
    else:
        chunks = _structure_aware_chunk(text, source_pdf, config, page_boundaries)

    # Fallback if no chunks produced
    if not chunks and text.strip():
        chunks = _fallback_chunk(text, source_pdf, config)

    return chunks, ChunkingStats(total_chunks=len(chunks))


def _generate_rerank_text(
    text: str,
    section_path: list[str],
    chunk_type: ChunkType,
) -> str:
    """Generate enhanced text for reranking with section context."""
    if chunk_type == ChunkType.TABLE:
        return _table_to_sentences(text)
    else:
        if section_path:
            prefix = " > ".join(section_path) + "\n"
            return prefix + text
        return text


def _table_to_sentences(table_text: str) -> str:
    """Convert markdown table to dense sentence representation.

    Example: | Name | Value | -> "Name: Alpha, Value: 100."
    """
    lines = table_text.strip().split('\n')
    if len(lines) < 2:
        return table_text

    headers = [h.strip() for h in lines[0].split('|') if h.strip()]
    if not headers:
        return table_text

    data_rows = []
    for line in lines[1:]:
        if re.match(r'^[\|\s\-:]+$', line.strip()):
            continue
        cells = [c.strip() for c in line.split('|') if c.strip()]
        if cells:
            data_rows.append(cells)

    sentences = []
    for row in data_rows[:10]:
        parts = []
        for i, cell in enumerate(row):
            if i < len(headers) and cell:
                parts.append(f"{headers[i]}: {cell}")
        if parts:
            sentences.append(", ".join(parts))

    return f"[TABLE] " + ". ".join(sentences) + "." if sentences else table_text
```

---

## Cell 3 — Indexing: Dense (FAISS) + Sparse (BM25)

Building and managing dense vector and sparse keyword indices.

```python
# src/retrieval/faiss_index.py - Dense Retrieval

@dataclass
class FAISSConfig:
    model_name: str = "BAAI/bge-small-en-v1.5"
    index_type: str = "Flat"
    nprobe: int = 10
    normalize: bool = True
    batch_size: int = 32


class FAISSIndex:
    """FAISS dense retrieval index with sentence transformer embeddings."""

    def __init__(self, config: Optional[FAISSConfig] = None):
        self.config = config or FAISSConfig()
        self.index = None
        self.model = None
        self.chunk_ids: list[str] = []
        self.dimension: int = 0

    def _load_model(self):
        if self.model is not None:
            return
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.config.model_name, device="cpu")

    def build(self, chunks: list[dict], text_field: str = "text", id_field: str = "chunk_id") -> float:
        import faiss
        start_time = time.perf_counter()
        self._load_model()

        texts = [chunk.get(text_field, "") for chunk in chunks]
        self.chunk_ids = [chunk.get(id_field, "") for chunk in chunks]

        embeddings = self.model.encode(
            texts, batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize, convert_to_numpy=True
        )
        embeddings = np.array(embeddings).astype('float32')
        self.dimension = embeddings.shape[1]

        if self.config.index_type == "Flat":
            self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings)
        return time.perf_counter() - start_time

    def search(self, query: str, top_k: int = 10) -> list[FAISSResult]:
        self._load_model()
        query_embedding = self.model.encode([query], normalize_embeddings=self.config.normalize)
        query_embedding = np.array(query_embedding).astype('float32')
        scores, indices = self.index.search(query_embedding, top_k)

        return [FAISSResult(chunk_id=self.chunk_ids[idx], score=float(score), rank=rank)
                for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), 1)
                if 0 <= idx < len(self.chunk_ids)]


# src/retrieval/bm25_index.py - Sparse Retrieval

NEGATION_WORDS = frozenset({'not', 'no', 'never', 'none', 'neither', 'nor', ...})


@dataclass
class BM25Config:
    k1: float = 1.5
    b: float = 0.75
    lowercase: bool = True
    remove_stopwords: bool = False
    split_camel_case: bool = True
    split_snake_case: bool = True
    preserve_numbers: bool = True
    light_stemming: bool = False


def tokenize_enhanced(
    text: str, lowercase: bool = True, remove_stopwords: bool = False,
    split_camel_case: bool = True, split_snake_case: bool = True,
    preserve_numbers: bool = True, light_stemming: bool = False
) -> list[str]:
    """Enhanced tokenizer with camelCase/snake_case splitting and number preservation."""
    tokens = []
    token_pattern = re.compile(r'[$€£¥]?\d+(?:,\d{3})*(?:\.\d+)?%?|[a-zA-Z_][a-zA-Z0-9_]*', re.VERBOSE)

    for token in token_pattern.findall(text):
        is_numeric = bool(re.match(r'^[$€£¥]?\d', token))
        if is_numeric:
            if preserve_numbers:
                tokens.append(token.replace(',', ''))
            continue

        parts = _split_snake_case(token) if split_snake_case and '_' in token else [token]
        if split_camel_case:
            expanded = []
            for part in parts:
                if re.search(r'[a-z][A-Z]|[A-Z]{2,}[a-z]', part):
                    expanded.extend(_split_camel_case(part))
                else:
                    expanded.append(part)
            parts = expanded

        for part in parts:
            if lowercase:
                part = part.lower()
            if remove_stopwords and part in STOPWORDS and part not in NEGATION_WORDS:
                continue
            if part:
                tokens.append(part)
    return tokens


class BM25Index:
    """BM25 sparse retrieval index."""

    def __init__(self, config: Optional[BM25Config] = None):
        self.config = config or BM25Config()
        self.bm25 = None
        self.chunk_ids: list[str] = []
        self.corpus: list[list[str]] = []

    def build(self, chunks: list[dict], text_field: str = "text", id_field: str = "chunk_id") -> float:
        from rank_bm25 import BM25Okapi
        start_time = time.perf_counter()

        self.chunk_ids = [chunk.get(id_field, "") for chunk in chunks]
        self.corpus = [self._tokenize(chunk.get(text_field, "")) for chunk in chunks]
        self.bm25 = BM25Okapi(self.corpus, k1=self.config.k1, b=self.config.b)
        return time.perf_counter() - start_time

    def search(self, query: str, top_k: int = 10) -> list[BM25Result]:
        query_tokens = self._tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [BM25Result(chunk_id=self.chunk_ids[idx], score=float(scores[idx]), rank=rank)
                for rank, idx in enumerate(top_indices, 1) if scores[idx] > 0]


# src/retrieval/index_build.py - Index Orchestration

def build_indices(chunks: list[dict], output_dir: Path, config: Optional[IndexConfig] = None) -> IndexBuildResult:
    """Build FAISS and BM25 indices from chunks."""
    config = config or IndexConfig()
    result = IndexBuildResult(num_chunks=len(chunks))

    if config.sparse_enabled:
        bm25_index = BM25Index(BM25Config(k1=config.bm25_k1, b=config.bm25_b))
        result.bm25_build_time = bm25_index.build(chunks)
        result.bm25_index = bm25_index

    if config.dense_enabled:
        faiss_index = FAISSIndex(FAISSConfig(model_name=config.embedding_model))
        result.faiss_build_time = faiss_index.build(chunks)
        result.faiss_index = faiss_index

    # Save chunk lookup for retrieval
    chunk_lookup = {c['chunk_id']: c for c in chunks}
    with open(output_dir / "chunk_lookup.json", 'w') as f:
        json.dump(chunk_lookup, f)

    return result
```

---

## Cell 4 — Retrieval Modes: Dense-only / Sparse-only / Hybrid (RRF)

Reciprocal Rank Fusion combining dense and sparse retrieval results.

```python
# src/retrieval/fusion_rrf.py

@dataclass
class FusionResult:
    """Fused retrieval result."""
    chunk_id: str
    rrf_score: float
    dense_score: float
    dense_rank: int
    sparse_score: float
    sparse_rank: int
    final_rank: int


def rrf_fusion(
    dense_results: list[Any],
    sparse_results: list[Any],
    k: int = 60,
    dense_weight: float = 0.5,
    sparse_weight: float = 0.5,
    top_k: int = 10,
) -> list[FusionResult]:
    """Combine dense and sparse results using Reciprocal Rank Fusion.

    RRF formula: score = sum(weight / (k + rank)) for each result list
    """
    dense_map = {r.chunk_id: (r.score, r.rank) for r in dense_results}
    sparse_map = {r.chunk_id: (r.score, r.rank) for r in sparse_results}
    all_ids = set(dense_map.keys()) | set(sparse_map.keys())

    scored_results = []
    for chunk_id in all_ids:
        dense_score, dense_rank = dense_map.get(chunk_id, (0.0, 9999))
        sparse_score, sparse_rank = sparse_map.get(chunk_id, (0.0, 9999))

        rrf_score = 0.0
        if chunk_id in dense_map:
            rrf_score += dense_weight / (k + dense_rank)
        if chunk_id in sparse_map:
            rrf_score += sparse_weight / (k + sparse_rank)

        scored_results.append({
            'chunk_id': chunk_id, 'rrf_score': rrf_score,
            'dense_score': dense_score, 'dense_rank': dense_rank,
            'sparse_score': sparse_score, 'sparse_rank': sparse_rank,
        })

    scored_results.sort(key=lambda x: (-x['rrf_score'], x['chunk_id']))
    return [FusionResult(**item, final_rank=rank) for rank, item in enumerate(scored_results[:top_k], 1)]


def dense_only(dense_results: list[Any], top_k: int = 10) -> list[FusionResult]:
    """Convert dense-only results to FusionResult format."""
    return [FusionResult(
        chunk_id=r.chunk_id, rrf_score=r.score, dense_score=r.score, dense_rank=r.rank,
        sparse_score=0.0, sparse_rank=9999, final_rank=rank
    ) for rank, r in enumerate(dense_results[:top_k], 1)]


def sparse_only(sparse_results: list[Any], top_k: int = 10) -> list[FusionResult]:
    """Convert sparse-only results to FusionResult format."""
    return [FusionResult(
        chunk_id=r.chunk_id, rrf_score=r.score, dense_score=0.0, dense_rank=9999,
        sparse_score=r.score, sparse_rank=r.rank, final_rank=rank
    ) for rank, r in enumerate(sparse_results[:top_k], 1)]


class HybridRetriever:
    """Hybrid retriever combining dense and sparse search with RRF."""

    def __init__(self, faiss_index, bm25_index, rrf_k: int = 60, rrf_candidates: int = 60):
        self.faiss = faiss_index
        self.bm25 = bm25_index
        self.rrf_k = rrf_k
        self.rrf_candidates = rrf_candidates

    def search(self, query: str, top_k: int = 10, mode: str = "hybrid") -> list[FusionResult]:
        if mode == "dense":
            return dense_only(self.faiss.search(query, top_k), top_k)
        elif mode == "sparse":
            return sparse_only(self.bm25.search(query, top_k), top_k)
        else:  # hybrid
            fetch_k = max(self.rrf_candidates, top_k)
            dense_results = self.faiss.search(query, fetch_k) if self.faiss else []
            sparse_results = self.bm25.search(query, fetch_k) if self.bm25 else []
            return rrf_fusion(dense_results, sparse_results, k=self.rrf_k, top_k=top_k)

    def get_raw_results(self, query: str, top_k: int = 10) -> tuple[list, list]:
        """Get raw dense and sparse results for conditional reranking."""
        dense = self.faiss.search(query, top_k) if self.faiss else []
        sparse = self.bm25.search(query, top_k) if self.bm25 else []
        return dense, sparse
```

---

## Cell 5 — Cross-Encoder Reranking (Optional)

Conditional and two-stage reranking with candidate sweep c={10,20,40,60}.

```python
# src/retrieval/rerank.py

@dataclass
class ConditionalRerankConfig:
    skip_when_top1_agrees: bool = True
    skip_margin_threshold: float = 0.15
    two_stage_enabled: bool = True
    two_stage_top_n: int = 20
    prefer_text_rerank: bool = True


@dataclass
class RerankDecision:
    should_rerank: bool
    reason: str
    dense_top1: Optional[str] = None
    sparse_top1: Optional[str] = None
    dense_margin: float = 0.0
    sparse_margin: float = 0.0


def check_should_rerank(
    dense_results: list, sparse_results: list, config: Optional[ConditionalRerankConfig] = None
) -> RerankDecision:
    """Decide whether to skip reranking based on retrieval confidence.

    Skip conditions:
    1. Dense and sparse agree on top-1 chunk_id
    2. AND at least one has margin > threshold
    """
    config = config or ConditionalRerankConfig()
    decision = RerankDecision(should_rerank=True, reason="default")

    if len(dense_results) < 2 or len(sparse_results) < 2:
        return decision

    dense_top1 = dense_results[0].chunk_id
    sparse_top1 = sparse_results[0].chunk_id

    # Compute relative margins
    dense_margin = (dense_results[0].score - dense_results[1].score) / dense_results[0].score if dense_results[0].score > 0 else 0
    sparse_margin = (sparse_results[0].score - sparse_results[1].score) / sparse_results[0].score if sparse_results[0].score > 0 else 0

    decision.dense_top1, decision.sparse_top1 = dense_top1, sparse_top1
    decision.dense_margin, decision.sparse_margin = dense_margin, sparse_margin

    if config.skip_when_top1_agrees and dense_top1 == sparse_top1:
        if dense_margin > config.skip_margin_threshold or sparse_margin > config.skip_margin_threshold:
            decision.should_rerank = False
            decision.reason = f"top1 agrees, margin: dense={dense_margin:.3f}, sparse={sparse_margin:.3f}"

    return decision


@lru_cache(maxsize=1)
def get_cross_encoder(model_name: str = DEFAULT_RERANK_MODEL):
    """Load CrossEncoder model with caching."""
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name)


def cross_encoder_rerank(
    query: str, candidates: list[dict], top_k: int = 10,
    model_name: str = DEFAULT_RERANK_MODEL, prefer_text_rerank: bool = True,
    batch_size: int = 16, max_chars: int = 512
) -> list[CrossEncoderResult]:
    """Rerank candidates using CrossEncoder."""
    if not candidates:
        return []

    texts = [get_rerank_text(c, prefer_text_rerank)[:max_chars] for c in candidates]
    model = get_cross_encoder(model_name)
    pairs = [(query, text) for text in texts]
    scores = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)

    scored = [{'chunk_id': c['chunk_id'], 'text': c.get('text', ''),
               'original_score': c.get('score', 0.0), 'original_rank': c.get('rank', i+1),
               'rerank_score': float(s)} for i, (c, s) in enumerate(zip(candidates, scores))]
    scored.sort(key=lambda x: (-x['rerank_score'], x['chunk_id']))

    return [CrossEncoderResult(**item, final_rank=rank) for rank, item in enumerate(scored[:top_k], 1)]


def two_stage_rerank(
    query: str, candidates: list[dict], chunk_lookup: dict, config: ConditionalRerankConfig,
    top_k: int = 10, model_name: str = DEFAULT_RERANK_MODEL
) -> tuple[list[CrossEncoderResult], bool]:
    """Two-stage reranking to reduce cross-encoder workload.

    Stage 1: Select top_n from initial pool
    Stage 2: Apply cross-encoder only to top_n
    """
    stage1_n = min(config.two_stage_top_n, len(candidates))
    sorted_candidates = sorted(candidates, key=lambda x: -x.get('score', 0.0))[:stage1_n]

    # Enrich with text_rerank
    enriched = [{**c, 'text_rerank': chunk_lookup.get(c['chunk_id'], {}).get('text_rerank')}
                for c in sorted_candidates]

    results = cross_encoder_rerank(query, enriched, top_k, model_name, config.prefer_text_rerank)
    return results, True
```

---

## Cell 6 — Evaluation Metrics

Implementation of P@k, R@k, MRR, and EvidenceHit@10.

```python
# src/eval/metrics.py

def compute_precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> MetricResult:
    """Precision@k = |relevant in top-k| / k"""
    top_k = retrieved_ids[:k]
    relevant_in_k = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    precision = relevant_in_k / k if k > 0 else 0.0
    return MetricResult(name=f"precision@{k}", value=precision,
                        details={"relevant_in_k": relevant_in_k, "k": k})


def compute_recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> MetricResult:
    """Recall@k = |relevant in top-k| / |total relevant|"""
    if not relevant_ids:
        return MetricResult(name=f"recall@{k}", value=1.0, details={"k": k})
    top_k = retrieved_ids[:k]
    relevant_in_k = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    recall = relevant_in_k / len(relevant_ids)
    return MetricResult(name=f"recall@{k}", value=recall,
                        details={"relevant_in_k": relevant_in_k, "total_relevant": len(relevant_ids)})


def compute_evidence_hit(retrieved_ids: list[str], gold_ids: set[str], k: int) -> MetricResult:
    """evidence_hit@k = 1.0 if ANY gold chunk appears in top-k, else 0.0"""
    if not gold_ids:
        return MetricResult(name=f"evidence_hit@{k}", value=1.0, details={"reason": "no gold_ids"})
    top_k = retrieved_ids[:k]
    hit = any(rid in gold_ids for rid in top_k)
    return MetricResult(name=f"evidence_hit@{k}", value=1.0 if hit else 0.0,
                        details={"hit": hit, "gold_count": len(gold_ids)})


def compute_mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> MetricResult:
    """MRR = 1 / rank of first relevant document"""
    for rank, doc_id in enumerate(retrieved_ids, 1):
        if doc_id in relevant_ids:
            return MetricResult(name="mrr", value=1.0/rank, details={"first_relevant_rank": rank})
    return MetricResult(name="mrr", value=0.0, details={"first_relevant_rank": None})


def get_relevant_chunk_ids(question, chunk_lookup: dict, match_by_page: bool = True) -> set[str]:
    """Get relevant chunk IDs for a question based on evidence."""
    relevant = set()
    for evidence in question.evidence:
        for chunk_id, chunk in chunk_lookup.items():
            if chunk.get('source_pdf', '') != evidence.pdf:
                continue
            if evidence.page is not None and match_by_page:
                chunk_pages = chunk.get('page_span', [])
                if chunk_pages and evidence.page in chunk_pages:
                    relevant.add(chunk_id)
            else:
                relevant.add(chunk_id)
            if evidence.span and evidence.span.lower() in chunk.get('text', '').lower():
                relevant.add(chunk_id)
    return relevant


@dataclass
class AggregatedMetrics:
    precision_at_k: dict[int, float]
    recall_at_k: dict[int, float]
    exact_match: float
    token_f1: float
    evidence_hit_at_10: float
    mrr: float
    total_questions: int


def aggregate_metrics(per_question_metrics: list[dict], k_values: list[int] = [1,3,5,10]) -> AggregatedMetrics:
    """Aggregate per-question metrics into summary statistics."""
    n = len(per_question_metrics)
    if n == 0:
        return AggregatedMetrics({}, {}, 0.0, 0.0, 0.0, 0.0, 0)

    max_k = max(k_values)
    precision_at_k = {k: sum(m.get(f"precision@{k}", 0) for m in per_question_metrics)/n for k in k_values}
    recall_at_k = {k: sum(m.get(f"recall@{k}", 0) for m in per_question_metrics)/n for k in k_values}
    evidence_hit = sum(m.get(f"evidence_hit@{max_k}", 0) for m in per_question_metrics)/n
    mrr = sum(m.get('mrr', 0) for m in per_question_metrics)/n

    return AggregatedMetrics(precision_at_k, recall_at_k, 0.0, 0.0, evidence_hit, mrr, n)
```

---

## Cell 7 — Latency Measurement

Cold-start vs warm mean timing separation.

```python
# src/eval/latency.py

@dataclass
class LatencyRecord:
    operation: str
    duration_ms: float
    timestamp: float
    metadata: dict = field(default_factory=dict)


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


class LatencyTracker:
    """Track and analyze latencies for operations."""

    def __init__(self):
        self.records: list[LatencyRecord] = []
        self._current_op: Optional[str] = None
        self._start_time: Optional[float] = None

    def track(self, operation: str, metadata: dict = None):
        """Context manager for tracking an operation."""
        return _LatencyContext(self, operation, metadata or {})

    def start(self, operation: str):
        self._current_op = operation
        self._start_time = time.perf_counter()

    def stop(self, metadata: dict = None) -> float:
        if self._start_time is None:
            return 0.0
        duration = (time.perf_counter() - self._start_time) * 1000
        self.records.append(LatencyRecord(self._current_op or "unknown", duration, time.time(), metadata or {}))
        self._current_op = None
        self._start_time = None
        return duration

    def get_stats(self, operation: Optional[str] = None) -> dict[str, LatencyStats]:
        by_op: dict[str, list[float]] = {}
        for record in self.records:
            if operation and record.operation != operation:
                continue
            by_op.setdefault(record.operation, []).append(record.duration_ms)

        stats = {}
        for op, durations in by_op.items():
            sorted_d = sorted(durations)
            n = len(sorted_d)
            stats[op] = LatencyStats(
                operation=op, count=n, mean_ms=mean(durations), median_ms=median(durations),
                std_ms=stdev(durations) if n > 1 else 0.0, min_ms=min(durations), max_ms=max(durations),
                p95_ms=sorted_d[int(n*0.95)] if n > 1 else sorted_d[-1],
                p99_ms=sorted_d[int(n*0.99)] if n > 1 else sorted_d[-1]
            )
        return stats

    def save_csv(self, path: Path):
        with open(path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['operation', 'duration_ms', 'timestamp', 'metadata'])
            for r in self.records:
                writer.writerow([r.operation, r.duration_ms, r.timestamp, json.dumps(r.metadata)])


# src/eval/evaluate.py - Cold-start timing

@dataclass
class ColdStartTiming:
    """Cold-start timing measurements (milliseconds)."""
    index_load_time_ms: float = 0.0
    embed_model_load_time_ms: float = 0.0
    rerank_model_load_time_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.index_load_time_ms + self.embed_model_load_time_ms + self.rerank_model_load_time_ms
```

---

## Cell 8 — Experiment Runner

Runs all configurations and saves results.

```python
# src/eval/evaluate.py

def run_evaluation(
    questions: QuestionSet,
    retriever,
    chunk_lookup: dict[str, dict],
    config: Optional[EvalConfig] = None,
    output_dir: Optional[Path] = None,
    cold_start: Optional[ColdStartTiming] = None,
) -> EvalResult:
    """Run evaluation on a set of questions."""
    config = config or EvalConfig()
    cold_start = cold_start or ColdStartTiming()

    result = EvalResult(config=config, cold_start=cold_start)
    latency_tracker = LatencyTracker()
    eval_loop_start = time.perf_counter()
    per_question_metrics = []

    for question in questions.questions:
        q_result = _evaluate_question(question, retriever, chunk_lookup, config, latency_tracker)
        result.per_question.append(q_result)
        per_question_metrics.append(q_result.metrics)

    result.eval_loop_time_ms = (time.perf_counter() - eval_loop_start) * 1000
    result.aggregated = aggregate_metrics(per_question_metrics, config.k_values)

    # Save results
    if output_dir:
        _save_eval_results(result, output_dir, latency_tracker)

    return result


def _evaluate_question(
    question: Question, retriever, chunk_lookup: dict, config: EvalConfig, latency_tracker: LatencyTracker
) -> QuestionResult:
    """Evaluate a single question (retrieval-only)."""
    question_start = time.perf_counter()
    q_result = QuestionResult(qid=question.qid, question=question.question, retrieved_ids=[], retrieved_texts=[])

    final_top_k = max(config.k_values)
    fetch_k = max(final_top_k, config.rerank_candidates) if config.rerank else final_top_k

    # Retrieval
    with latency_tracker.track("retrieval", {"qid": question.qid}):
        search_results = retriever.search(question.question, top_k=fetch_k, mode=config.retrieval_mode)

    # Optional reranking with conditional skip
    if config.rerank and search_results:
        from ..retrieval.rerank import check_should_rerank, two_stage_rerank, ConditionalRerankConfig

        should_rerank = True
        if config.rerank_skip_when_confident:
            dense_results, sparse_results = retriever.get_raw_results(question.question, fetch_k)
            decision = check_should_rerank(dense_results, sparse_results)
            should_rerank = decision.should_rerank

        if should_rerank:
            candidates = [{'chunk_id': r.chunk_id, 'text': chunk_lookup.get(r.chunk_id, {}).get('text', ''),
                           'score': r.rrf_score, 'rank': r.final_rank} for r in search_results[:config.rerank_candidates]]

            with latency_tracker.track("rerank", {"qid": question.qid}):
                rerank_cfg = ConditionalRerankConfig(two_stage_enabled=config.rerank_two_stage)
                reranked, _ = two_stage_rerank(question.question, candidates, chunk_lookup, rerank_cfg, final_top_k)
            q_result.retrieved_ids = [r.chunk_id for r in reranked]
        else:
            q_result.retrieved_ids = [r.chunk_id for r in search_results[:final_top_k]]
    else:
        q_result.retrieved_ids = [r.chunk_id for r in search_results[:final_top_k]]

    # Compute metrics
    relevant_ids = get_relevant_chunk_ids(question, chunk_lookup)
    for k in config.k_values:
        q_result.metrics[f"precision@{k}"] = compute_precision_at_k(q_result.retrieved_ids, relevant_ids, k).value
        q_result.metrics[f"recall@{k}"] = compute_recall_at_k(q_result.retrieved_ids, relevant_ids, k).value
    q_result.metrics['mrr'] = compute_mrr(q_result.retrieved_ids, relevant_ids).value
    q_result.metrics[f"evidence_hit@{max(config.k_values)}"] = compute_evidence_hit(q_result.retrieved_ids, relevant_ids, max(config.k_values)).value

    q_result.total_time_ms = (time.perf_counter() - question_start) * 1000
    return q_result


def _save_eval_results(result: EvalResult, output_dir: Path, latency_tracker: LatencyTracker):
    """Save evaluation results to files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # metrics.json
    metrics_data = {
        "eval_mode": result.config.eval_mode,
        "retrieval_mode": result.config.retrieval_mode,
        "rerank_enabled": result.config.rerank,
        "precision_at_k": result.aggregated.precision_at_k,
        "recall_at_k": result.aggregated.recall_at_k,
        "mrr": result.aggregated.mrr,
        "evidence_hit@10": result.aggregated.evidence_hit_at_10,
        "total_questions": result.aggregated.total_questions,
        "cold_start_total_time_ms": result.cold_start.total_ms,
        "eval_loop_time_ms": result.eval_loop_time_ms,
    }
    with open(output_dir / "metrics.json", 'w') as f:
        json.dump(metrics_data, f, indent=2)

    # per_q_results.jsonl
    with open(output_dir / "per_q_results.jsonl", 'w') as f:
        for q in result.per_question:
            json.dump({"qid": q.qid, "metrics": q.metrics, "total_time_ms": q.total_time_ms}, f)
            f.write('\n')

    # latency.csv
    latency_tracker.save_csv(output_dir / "latency.csv")
```

---

## Cell 9 — CLI Commands to Reproduce

Commands for all 7 configurations on Windows PowerShell, repo root as working dir.

```powershell
# ===============================================================
# LOCALRAG++ EVALUATION COMMANDS
# Run from: C:\D\edgedownloads\localrag\repo
# ===============================================================

# --- STEP 0: Environment Setup ---
# Activate virtual environment (if using .venv)
.\.venv\Scripts\Activate.ps1

# Verify installation
python -m src.main info

# --- STEP 1: Ingest PDFs (batch mode) ---
python -m src.main ingest-batch data/pdfs --out data/outputs --limit 50

# --- STEP 2: Build Indices ---
python -m src.main build-index data/outputs/runs --out data/outputs/indices

# --- STEP 3: Generate Questions (if not present) ---
python -m src.main generate-questions `
    --chunk-lookup data/outputs/indices/chunk_lookup.json `
    --out data/questions/questions.jsonl

# ===============================================================
# --- STEP 4: Run All 7 Evaluation Configurations ---
# ===============================================================

# --- Configuration 1: Dense-only (FAISS) ---
python -m src.main eval data/questions/questions.jsonl `
    --index-dir data/outputs/indices `
    --out data/outputs/eval/dense_only `
    --mode dense --no-rerank

# --- Configuration 2: Sparse-only (BM25) ---
python -m src.main eval data/questions/questions.jsonl `
    --index-dir data/outputs/indices `
    --out data/outputs/eval/sparse_only `
    --mode sparse --no-rerank

# --- Configuration 3: Hybrid (RRF, no rerank) ---
python -m src.main eval data/questions/questions.jsonl `
    --index-dir data/outputs/indices `
    --out data/outputs/eval/hybrid_no_rerank `
    --mode hybrid --no-rerank

# --- Configuration 4: Hybrid + Rerank, c=10 candidates ---
python -m src.main eval data/questions/questions.jsonl `
    --index-dir data/outputs/indices `
    --out data/outputs/eval/hybrid_rerank_c10 `
    --mode hybrid --rerank --rerank-candidates 10

# --- Configuration 5: Hybrid + Rerank, c=20 candidates ---
python -m src.main eval data/questions/questions.jsonl `
    --index-dir data/outputs/indices `
    --out data/outputs/eval/hybrid_rerank_c20 `
    --mode hybrid --rerank --rerank-candidates 20

# --- Configuration 6: Hybrid + Rerank, c=40 candidates ---
python -m src.main eval data/questions/questions.jsonl `
    --index-dir data/outputs/indices `
    --out data/outputs/eval/hybrid_rerank_c40 `
    --mode hybrid --rerank --rerank-candidates 40

# --- Configuration 7: Hybrid + Rerank, c=60 candidates ---
python -m src.main eval data/questions/questions.jsonl `
    --index-dir data/outputs/indices `
    --out data/outputs/eval/hybrid_rerank_c60 `
    --mode hybrid --rerank --rerank-candidates 60

# ===============================================================
# --- QUICK MODE (Fast Validation, 3-4 min) ---
# ===============================================================
python -m src.main quick `
    --pdf-dir data/pdfs `
    --questions data/questions/questions.jsonl `
    --pdf-limit 3 --max-questions 20 `
    --retrieval-mode hybrid --rerank

# ===============================================================
# --- ABLATION STUDIES ---
# ===============================================================
python -m src.main ablations data/pdfs data/questions/questions.jsonl `
    --out data/outputs/ablations `
    --pdf-limit 10 --question-limit 50
```

---

## Cell 10 — Output Locations and Expected Artifacts

```
C:\D\edgedownloads\localrag\repo\data\
├── pdfs/                           # Input PDFs (place your documents here)
├── questions/
│   └── questions.jsonl             # 114-question benchmark dataset
│
└── outputs/
    ├── runs/
    │   └── <run_timestamp>/
    │       └── <pdf_stem>/
    │           ├── <pdf>_extracted.md      # Raw markdown from converter
    │           ├── <pdf>_cleaned.md        # Post-cleanup markdown
    │           ├── <pdf>_chunks.jsonl      # Chunked output (1 JSON per line)
    │           ├── <pdf>_manifest.json     # Processing metadata
    │           └── run_meta.json           # Cache info (SHA256, config)
    │
    ├── indices/
    │   ├── faiss_index.faiss       # FAISS binary index file
    │   ├── faiss_index.meta        # FAISS metadata (chunk_ids, dimension)
    │   ├── bm25_index.pkl          # BM25 pickled index object
    │   ├── chunk_lookup.json       # All chunks by ID (for reranking/output)
    │   └── index_fingerprint.txt   # Cache fingerprint for index reuse
    │
    └── eval/
        ├── <config_name>/
        │   ├── metrics.json        # Aggregated metrics + timing
        │   ├── per_q_results.jsonl # Per-question results + timing
        │   └── latency.csv         # Detailed per-operation latency records
        │
        └── ablations/
            └── <ablation_config>/
                └── metrics.json

# Example metrics.json structure:
{
  "eval_mode": "retrieval",
  "retrieval_mode": "hybrid",
  "rerank_enabled": true,
  "rerank_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
  "rerank_candidates": 20,
  "precision_at_k": {"1": 0.75, "3": 0.68, "5": 0.65, "10": 0.60},
  "recall_at_k": {"1": 0.22, "3": 0.48, "5": 0.62, "10": 0.78},
  "mrr": 0.82,
  "evidence_hit@10": 0.88,
  "total_questions": 114,
  "cold_start_total_time_ms": 3545,
  "eval_loop_time_ms": 12350,
  "total_time_ms": 15895
}
```

---

## Configuration Reference

```yaml
# configs/default.yaml (key parameters)
retrieval:
  top_k: 10
  dense:
    enabled: true
    index_type: "Flat"
  sparse:
    enabled: true
    k1: 1.5
    b: 0.75
  fusion:
    method: rrf
    rrf_k: 60
    dense_weight: 0.5
    sparse_weight: 0.5
  rerank:
    enabled: true
    skip_when_confident: true
    skip_margin: 0.15
    two_stage: true
    two_stage_top_n: 20
```

---

*End of Appendix A*
