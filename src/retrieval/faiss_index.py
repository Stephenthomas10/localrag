"""FAISS dense retrieval index with sentence transformers."""

import json
import pickle
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
import time
import numpy as np
from loguru import logger


@dataclass
class FAISSConfig:
    """FAISS index configuration."""
    model_name: str = "BAAI/bge-small-en-v1.5"
    index_type: str = "Flat"  # Flat, IVF, HNSW
    nprobe: int = 10  # For IVF indices
    normalize: bool = True
    batch_size: int = 32
    show_progress: bool = True


@dataclass
class FAISSResult:
    """Single FAISS search result."""
    chunk_id: str
    score: float
    rank: int


class FAISSIndex:
    """
    FAISS dense retrieval index with sentence transformer embeddings.

    Supports multiple index types:
    - Flat: Exact search, best quality
    - IVF: Approximate search, faster for large indices
    """

    def __init__(self, config: Optional[FAISSConfig] = None):
        self.config = config or FAISSConfig()
        self.index = None
        self.model = None
        self.chunk_ids: list[str] = []
        self.dimension: int = 0
        self.build_time: float = 0.0
        self.embedding_time: float = 0.0

    def _load_model(self):
        """Load the embedding model."""
        if self.model is not None:
            return

        from sentence_transformers import SentenceTransformer

        logger.info(f"Loading embedding model: {self.config.model_name}")
        start = time.perf_counter()

        self.model = SentenceTransformer(
            self.config.model_name,
            device="cpu",
        )

        load_time = time.perf_counter() - start
        logger.info(f"Model loaded in {load_time:.2f}s")

    def build(
        self,
        chunks: list[dict],
        text_field: str = "text",
        id_field: str = "chunk_id",
    ) -> float:
        """
        Build FAISS index from chunks.

        Args:
            chunks: List of chunk dictionaries
            text_field: Field containing text to embed
            id_field: Field containing chunk ID

        Returns:
            Build time in seconds
        """
        import faiss

        start_time = time.perf_counter()

        self._load_model()

        # Extract texts and IDs
        texts = []
        self.chunk_ids = []

        for chunk in chunks:
            texts.append(chunk.get(text_field, ""))
            self.chunk_ids.append(chunk.get(id_field, ""))

        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} chunks...")
        embed_start = time.perf_counter()

        embeddings = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            show_progress_bar=self.config.show_progress,
            normalize_embeddings=self.config.normalize,
            convert_to_numpy=True,
        )

        self.embedding_time = time.perf_counter() - embed_start
        logger.info(f"Embeddings generated in {self.embedding_time:.2f}s")

        # Build FAISS index
        embeddings = np.array(embeddings).astype('float32')
        self.dimension = embeddings.shape[1]

        if self.config.index_type == "Flat":
            self.index = faiss.IndexFlatIP(self.dimension)
        elif self.config.index_type == "IVF":
            nlist = min(100, len(texts) // 10)
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(
                quantizer, self.dimension, nlist, faiss.METRIC_INNER_PRODUCT
            )
            self.index.train(embeddings)
            self.index.nprobe = self.config.nprobe
        else:
            # Default to Flat
            self.index = faiss.IndexFlatIP(self.dimension)

        self.index.add(embeddings)

        self.build_time = time.perf_counter() - start_time
        logger.info(
            f"Built FAISS index ({self.config.index_type}) with "
            f"{len(chunks)} documents in {self.build_time:.2f}s"
        )

        return self.build_time

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[FAISSResult]:
        """
        Search the FAISS index.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of FAISSResult
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build() first.")

        self._load_model()

        # Encode query
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=self.config.normalize,
            convert_to_numpy=True,
        )
        query_embedding = np.array(query_embedding).astype('float32')

        # Search
        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), 1):
            if idx >= 0 and idx < len(self.chunk_ids):
                results.append(FAISSResult(
                    chunk_id=self.chunk_ids[idx],
                    score=float(score),
                    rank=rank,
                ))

        return results

    def save(self, path: Path):
        """Save index to disk."""
        import faiss

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        faiss_path = path.with_suffix('.faiss')
        faiss.write_index(self.index, str(faiss_path))

        # Save metadata
        meta_path = path.with_suffix('.meta')
        meta = {
            'config': self.config.__dict__,
            'chunk_ids': self.chunk_ids,
            'dimension': self.dimension,
        }
        with open(meta_path, 'wb') as f:
            pickle.dump(meta, f)

        logger.debug(f"Saved FAISS index to {path}")

    def load(self, path: Path):
        """Load index from disk."""
        import faiss

        path = Path(path)

        # Load FAISS index
        faiss_path = path.with_suffix('.faiss')
        self.index = faiss.read_index(str(faiss_path))

        # Load metadata
        meta_path = path.with_suffix('.meta')
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)

        self.config = FAISSConfig(**meta['config'])
        self.chunk_ids = meta['chunk_ids']
        self.dimension = meta['dimension']

        logger.debug(f"Loaded FAISS index from {path} ({len(self.chunk_ids)} docs)")


def estimate_faiss_build_time(
    num_chunks: int,
    model_name: str = "BAAI/bge-small-en-v1.5",
) -> tuple[float, str]:
    """
    Estimate FAISS index build time.

    Returns:
        Tuple of (estimated_seconds, explanation)
    """
    # Approximate times per chunk on CPU
    if "bge-small" in model_name:
        embed_per_chunk = 0.02  # ~50 chunks/sec
        model_size = "~130MB"
    elif "bge-m3" in model_name:
        embed_per_chunk = 0.1  # ~10 chunks/sec
        model_size = "~2GB"
    else:
        embed_per_chunk = 0.03
        model_size = "unknown"

    # FAISS indexing is very fast
    index_per_chunk = 0.001

    total = num_chunks * (embed_per_chunk + index_per_chunk)
    explanation = f"{num_chunks} chunks × {embed_per_chunk}s/chunk (model: {model_size})"

    return total, explanation


def check_model_cached(model_name: str) -> bool:
    """Check if the embedding model is already cached locally."""
    try:
        from sentence_transformers import SentenceTransformer
        import os

        cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
        model_dir = model_name.replace("/", "--")

        # Check common cache locations
        for pattern in [f"models--{model_dir}", model_dir]:
            if os.path.exists(os.path.join(cache_dir, pattern)):
                return True

        return False
    except Exception:
        return False
