"""BM25 sparse retrieval index."""

import json
import pickle
import re
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
import time
from loguru import logger


@dataclass
class BM25Config:
    """BM25 index configuration."""
    k1: float = 1.5
    b: float = 0.75
    lowercase: bool = True
    remove_stopwords: bool = False


@dataclass
class BM25Result:
    """Single BM25 search result."""
    chunk_id: str
    score: float
    rank: int


class BM25Index:
    """
    BM25 sparse retrieval index using rank_bm25.

    Provides fast keyword-based retrieval for hybrid search.
    """

    def __init__(self, config: Optional[BM25Config] = None):
        self.config = config or BM25Config()
        self.bm25 = None
        self.chunk_ids: list[str] = []
        self.corpus: list[list[str]] = []
        self.build_time: float = 0.0

    def build(
        self,
        chunks: list[dict],
        text_field: str = "text",
        id_field: str = "chunk_id",
    ) -> float:
        """
        Build BM25 index from chunks.

        Args:
            chunks: List of chunk dictionaries
            text_field: Field containing text to index
            id_field: Field containing chunk ID

        Returns:
            Build time in seconds
        """
        from rank_bm25 import BM25Okapi

        start_time = time.perf_counter()

        self.chunk_ids = []
        self.corpus = []

        for chunk in chunks:
            chunk_id = chunk.get(id_field, "")
            text = chunk.get(text_field, "")

            self.chunk_ids.append(chunk_id)
            tokens = self._tokenize(text)
            self.corpus.append(tokens)

        # Build BM25 index
        self.bm25 = BM25Okapi(
            self.corpus,
            k1=self.config.k1,
            b=self.config.b,
        )

        self.build_time = time.perf_counter() - start_time
        logger.info(f"Built BM25 index with {len(chunks)} documents in {self.build_time:.2f}s")

        return self.build_time

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[BM25Result]:
        """
        Search the BM25 index.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of BM25Result
        """
        if self.bm25 is None:
            raise RuntimeError("Index not built. Call build() first.")

        query_tokens = self._tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        # Get top-k indices
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        results = []
        for rank, idx in enumerate(top_indices, 1):
            if scores[idx] > 0:
                results.append(BM25Result(
                    chunk_id=self.chunk_ids[idx],
                    score=float(scores[idx]),
                    rank=rank,
                ))

        return results

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text for BM25."""
        if self.config.lowercase:
            text = text.lower()

        # Simple word tokenization
        tokens = re.findall(r'\b\w+\b', text)

        if self.config.remove_stopwords:
            stopwords = {
                'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at',
                'to', 'for', 'of', 'with', 'by', 'from', 'is', 'are',
                'was', 'were', 'be', 'been', 'being', 'have', 'has',
                'had', 'do', 'does', 'did', 'will', 'would', 'could',
                'should', 'may', 'might', 'must', 'that', 'this',
            }
            tokens = [t for t in tokens if t not in stopwords]

        return tokens

    def save(self, path: Path):
        """Save index to disk."""
        path = Path(path)
        data = {
            'config': self.config.__dict__,
            'chunk_ids': self.chunk_ids,
            'corpus': self.corpus,
        }

        with open(path, 'wb') as f:
            pickle.dump(data, f)

        logger.debug(f"Saved BM25 index to {path}")

    def load(self, path: Path):
        """Load index from disk."""
        from rank_bm25 import BM25Okapi

        path = Path(path)

        with open(path, 'rb') as f:
            data = pickle.load(f)

        self.config = BM25Config(**data['config'])
        self.chunk_ids = data['chunk_ids']
        self.corpus = data['corpus']

        self.bm25 = BM25Okapi(
            self.corpus,
            k1=self.config.k1,
            b=self.config.b,
        )

        logger.debug(f"Loaded BM25 index from {path} ({len(self.chunk_ids)} docs)")


def estimate_bm25_build_time(num_chunks: int) -> float:
    """Estimate BM25 index build time."""
    # BM25 is very fast: ~0.001s per chunk
    return num_chunks * 0.001
