"""BM25 sparse retrieval index."""

import json
import pickle
import re
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
import time
from loguru import logger


def _import_bm25():
    """Import BM25Okapi with helpful error message if missing.

    Returns:
        BM25Okapi class from rank_bm25

    Raises:
        ImportError: With installation instructions if rank_bm25 is not installed
    """
    try:
        from rank_bm25 import BM25Okapi
        return BM25Okapi
    except ImportError as e:
        raise ImportError(
            "rank-bm25 is required for BM25 sparse retrieval. "
            "Install it with: pip install rank-bm25>=0.2.2\n"
            "For offline installation, see PHASE1_NOTES.md"
        ) from e


# Negation words to preserve even if stopword removal is enabled
NEGATION_WORDS = frozenset({
    'not', 'no', 'never', 'none', 'neither', 'nor', 'nothing',
    'nobody', 'nowhere', 'without', "don't", "doesn't", "didn't",
    "won't", "wouldn't", "couldn't", "shouldn't", "isn't", "aren't",
    "wasn't", "weren't", "haven't", "hasn't", "hadn't", "cannot",
})

# Conservative suffix rules for light stemming (Porter-like but safer)
# Only applies unambiguous, high-frequency suffixes
SUFFIX_RULES = [
    # Plurals (safe)
    (r'ies$', 'y'),      # companies -> company
    (r'([^aeiou])es$', r'\1e'),  # sizes -> size
    (r'([^sxz])s$', r'\1'),  # cats -> cat (but not: miss, box, buzz)
    # Past tense (very conservative)
    (r'ied$', 'y'),      # studied -> study
    (r'([^aeiou])ed$', r'\1'),  # stopped -> stop (doubled consonant pattern handled separately)
    # Progressive (safe)
    (r'ing$', ''),       # running -> runn (will be handled by double consonant)
]


@dataclass
class BM25Config:
    """BM25 index configuration."""
    k1: float = 1.5
    b: float = 0.75
    lowercase: bool = True
    remove_stopwords: bool = False
    # Phase 1: Enhanced tokenization options
    split_camel_case: bool = True
    split_snake_case: bool = True
    preserve_numbers: bool = True  # Keep numeric tokens like "100", "3.14", "25%"
    light_stemming: bool = False  # Conservative suffix stripping (off by default)


# Stopwords set (kept outside for efficiency)
STOPWORDS = frozenset({
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at',
    'to', 'for', 'of', 'with', 'by', 'from', 'is', 'are',
    'was', 'were', 'be', 'been', 'being', 'have', 'has',
    'had', 'do', 'does', 'did', 'will', 'would', 'could',
    'should', 'may', 'might', 'must', 'that', 'this', 'it',
    'its', 'as', 'if', 'so', 'up', 'out', 'about', 'into',
    'through', 'during', 'before', 'after', 'above', 'below',
    'between', 'under', 'again', 'further', 'then', 'once',
    'here', 'there', 'when', 'where', 'why', 'how', 'all',
    'each', 'few', 'more', 'most', 'other', 'some', 'such',
    'only', 'own', 'same', 'than', 'too', 'very', 'just',
    'can', 'now', 'also', 'any', 'both', 'many', 'these',
    'those', 'which', 'who', 'whom', 'what', 'your', 'their',
    'his', 'her', 'our', 'my', 'me', 'him', 'them', 'us',
    'we', 'you', 'he', 'she', 'they', 'i', 'am',
})


def _split_camel_case(word: str) -> list[str]:
    """Split camelCase and PascalCase into separate words.

    Examples:
        camelCase -> ['camel', 'case']
        HTMLParser -> ['html', 'parser']
        getHTTPResponse -> ['get', 'http', 'response']
    """
    # Handle acronyms followed by lowercase: HTTPResponse -> HTTP, Response
    word = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', word)
    # Handle lowercase followed by uppercase: getResponse -> get_Response
    word = re.sub(r'([a-z])([A-Z])', r'\1_\2', word)
    return [part.lower() for part in word.split('_') if part]


def _split_snake_case(word: str) -> list[str]:
    """Split snake_case into separate words."""
    return [part for part in word.split('_') if part]


def _apply_light_stemming(word: str) -> str:
    """Apply very conservative suffix stripping.

    Only removes unambiguous suffixes that rarely change word meaning.
    Much lighter than Porter/Snowball to avoid over-stemming.
    """
    if len(word) < 4:
        return word

    original = word
    for pattern, replacement in SUFFIX_RULES:
        new_word = re.sub(pattern, replacement, word)
        if new_word != word and len(new_word) >= 3:
            word = new_word
            break  # Only apply one rule

    # Handle doubled consonants from -ing removal: running -> runn -> run
    if word != original and len(word) >= 3:
        if word[-1] == word[-2] and word[-1] in 'bcdfgklmnprstvz':
            word = word[:-1]

    return word


def tokenize_enhanced(
    text: str,
    lowercase: bool = True,
    remove_stopwords: bool = False,
    split_camel_case: bool = True,
    split_snake_case: bool = True,
    preserve_numbers: bool = True,
    light_stemming: bool = False,
) -> list[str]:
    """Enhanced tokenizer for BM25 with better handling of special cases.

    Features:
    - Preserves numeric tokens: "100", "3.14", "25%", "$100", "1,000"
    - Splits camelCase: "getUserId" -> ["get", "user", "id"]
    - Splits snake_case: "user_name" -> ["user", "name"]
    - Preserves negations even with stopword removal
    - Optional light stemming (conservative)

    Deterministic: same input always produces same output.

    IMPORTANT: camelCase/snake_case splitting happens BEFORE lowercasing
    to correctly detect case boundaries.
    """
    # DO NOT lowercase here - we need original case for camelCase splitting
    tokens = []

    # Regex to match various token types:
    # 1. Numbers with optional decimals, percentages, currency: $100, 3.14, 25%, 1,000
    # 2. Alphanumeric words (including underscores for snake_case)
    # Pattern order matters - more specific patterns first
    token_pattern = re.compile(
        r'''
        [$€£¥]?\d+(?:,\d{3})*(?:\.\d+)?%?  # Currency/numbers with decimals/percentages
        |
        \d+(?:\.\d+)?%?                      # Simple numbers/percentages
        |
        [a-zA-Z_][a-zA-Z0-9_]*               # Words (may contain underscores)
        ''',
        re.VERBOSE
    )

    raw_tokens = token_pattern.findall(text)

    for token in raw_tokens:
        # Check if it's a numeric token
        is_numeric = bool(re.match(r'^[$€£¥]?\d', token))

        if is_numeric:
            if preserve_numbers:
                # Clean up number formatting for consistency
                # Remove thousand separators, keep decimals
                cleaned = token.replace(',', '')
                tokens.append(cleaned)
            continue

        # Handle snake_case FIRST (before lowercasing)
        if split_snake_case and '_' in token:
            parts = _split_snake_case(token)
        else:
            parts = [token]

        # Handle camelCase BEFORE lowercasing to detect case boundaries
        if split_camel_case:
            expanded_parts = []
            for part in parts:
                # Check for camelCase patterns on original case
                if re.search(r'[a-z][A-Z]|[A-Z]{2,}[a-z]', part):
                    expanded_parts.extend(_split_camel_case(part))
                else:
                    expanded_parts.append(part)
            parts = expanded_parts

        # Process each part - NOW apply lowercase
        for part in parts:
            if not part:
                continue

            # Apply lowercase AFTER splitting
            if lowercase:
                part = part.lower()

            # Skip stopwords (but preserve negations)
            if remove_stopwords:
                if part in NEGATION_WORDS:
                    tokens.append(part)
                    continue
                if part in STOPWORDS:
                    continue

            # Apply light stemming if enabled
            if light_stemming:
                part = _apply_light_stemming(part)

            if part:
                tokens.append(part)

    return tokens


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
        BM25Okapi = _import_bm25()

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
        """Tokenize text for BM25 with enhanced handling.

        Improvements over naive tokenization:
        - Preserves numbers, decimals, percentages, currency
        - Splits camelCase and snake_case
        - Preserves negation words even with stopword removal
        - Optional light stemming (conservative suffix stripping)
        """
        return tokenize_enhanced(
            text,
            lowercase=self.config.lowercase,
            remove_stopwords=self.config.remove_stopwords,
            split_camel_case=self.config.split_camel_case,
            split_snake_case=self.config.split_snake_case,
            preserve_numbers=self.config.preserve_numbers,
            light_stemming=self.config.light_stemming,
        )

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
        BM25Okapi = _import_bm25()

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
