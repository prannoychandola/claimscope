from __future__ import annotations

import math
import re
import sys
from collections import Counter
from dataclasses import dataclass

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were",
    "with", "this", "these", "those", "than", "into", "under", "using",
    "use", "used", "we", "our", "their", "they", "which", "while",
}


def tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("Query text must be a string")
    return [term for term in TOKEN_RE.findall(text.lower()) if term not in STOPWORDS]

def _validate_documents(documents: list[tuple[str, str]]) -> tuple[list[str], list[str]]:
    if not documents:
        raise ValueError("At least one document is required")
    ids: list[str] = []
    texts: list[str] = []
    for doc_id, text in documents:
        normalized_id = str(doc_id).strip()
        if not normalized_id:
            raise ValueError("Document IDs must not be empty")
        if not isinstance(text, str):
            raise TypeError("Document text must be a string")
        ids.append(normalized_id)
        texts.append(text)
    if len(set(ids)) != len(ids):
        raise ValueError("Document IDs must be unique")
    return ids, texts


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    return min(top_k, 100)

@dataclass(frozen=True)
class RetrievalHit:
    doc_id: str
    score: float
    query_term_coverage: float


class BM25Retriever:
    def __init__(self, documents: list[tuple[str, str]], k1: float = 1.5, b: float = 0.75):
        if isinstance(k1, bool) or not isinstance(k1, (int, float)) or not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be finite and positive")
        if isinstance(b, bool) or not isinstance(b, (int, float)) or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be finite and between 0 and 1")
        self.ids, texts = _validate_documents(documents)
        self.tokens = [tokenize(text) for text in texts]
        self.lengths = [len(tokens) for tokens in self.tokens]
        self.avg_length = sum(self.lengths) / len(self.lengths) or 1.0
        self.k1 = k1
        self.b = b
        self.term_frequencies = [Counter(tokens) for tokens in self.tokens]
        self.document_frequency: Counter[str] = Counter()
        for tokens in self.tokens:
            self.document_frequency.update(set(tokens))

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        limit = _validate_top_k(top_k)
        terms = tokenize(query)
        if not terms:
            return []
        unique_terms = set(terms)
        scored: list[RetrievalHit] = []
        n_docs = len(self.ids)
        for index, frequencies in enumerate(self.term_frequencies):
            score = 0.0
            for term in terms:
                tf = frequencies.get(term, 0)
                if tf == 0:
                    continue
                df = self.document_frequency[term]
                idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
                norm = tf + self.k1 * (
                    1 - self.b + self.b * self.lengths[index] / self.avg_length
                )
                score += idf * tf * (self.k1 + 1) / norm
            if score <= 0:
                continue
            coverage = len(unique_terms.intersection(frequencies)) / max(len(unique_terms), 1)
            scored.append(RetrievalHit(self.ids[index], score, coverage))
        scored.sort(key=lambda hit: (-hit.score, hit.doc_id))
        return scored[:limit]


class TfidfRetriever:
    def __init__(self, documents: list[tuple[str, str]]):
        self.ids, texts = _validate_documents(documents)
        self.tokens = [tokenize(text) for text in texts]
        self.document_frequency: Counter[str] = Counter()
        for tokens in self.tokens:
            self.document_frequency.update(set(tokens))
        n_docs = len(self.ids)
        self.vectors: list[dict[str, float]] = []
        self.norms: list[float] = []
        for tokens in self.tokens:
            counts = Counter(tokens)
            vector = {
                term: (1 + math.log(count)) *
                (math.log((n_docs + 1) / (self.document_frequency[term] + 1)) + 1)
                for term, count in counts.items()
            }
            self.vectors.append(vector)
            self.norms.append(math.sqrt(sum(value * value for value in vector.values())) or 1.0)

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        limit = _validate_top_k(top_k)
        terms = tokenize(query)
        if not terms:
            return []
        query_counts = Counter(terms)
        n_docs = len(self.ids)
        query_vector = {
            term: (1 + math.log(count)) *
            (math.log((n_docs + 1) / (self.document_frequency.get(term, 0) + 1)) + 1)
            for term, count in query_counts.items()
        }
        query_norm = math.sqrt(sum(value * value for value in query_vector.values())) or 1.0
        unique_terms = set(terms)
        scored: list[RetrievalHit] = []
        for doc_id, vector, doc_norm in zip(self.ids, self.vectors, self.norms):
            common = unique_terms.intersection(vector)
            if not common:
                continue
            dot = sum(query_vector[term] * vector[term] for term in common)
            score = dot / (query_norm * doc_norm)
            coverage = len(common) / max(len(unique_terms), 1)
            scored.append(RetrievalHit(doc_id, score, coverage))
        scored.sort(key=lambda hit: (-hit.score, hit.doc_id))
        return scored[:limit]



def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievalHit]],
    top_k: int = 10,
    rank_constant: int = 60,
    weights: list[float] | None = None,
) -> list[RetrievalHit]:
    """Fuse ranked candidates without mixing incomparable raw scores."""
    limit = _validate_top_k(top_k)
    if isinstance(rank_constant, bool) or not isinstance(rank_constant, int) or rank_constant < 1:
        raise ValueError("rank_constant must be a positive integer")
    if weights is None:
        weights = [1.0] * len(ranked_lists)
    if len(weights) != len(ranked_lists) or any(
        isinstance(weight, bool) or not isinstance(weight, (int, float))
        or not math.isfinite(weight) or weight < 0 for weight in weights
    ):
        raise ValueError("weights must be finite, non-negative, and match the number of rankings")
    if ranked_lists and not any(weights):
        raise ValueError("At least one ranking must have a positive weight")
    scores: dict[str, float] = {}
    coverage: dict[str, float] = {}
    for hits, weight in zip(ranked_lists, weights):
        if weight == 0:
            continue
        seen: set[str] = set()
        for rank, hit in enumerate(hits, start=1):
            if hit.doc_id in seen:
                raise ValueError("A ranking must not contain duplicate document IDs")
            seen.add(hit.doc_id)
            scores[hit.doc_id] = scores.get(hit.doc_id, 0.0) + weight / (rank_constant + rank)
            coverage[hit.doc_id] = max(coverage.get(hit.doc_id, 0.0), hit.query_term_coverage)
    fused = [RetrievalHit(doc_id, score, coverage[doc_id]) for doc_id, score in scores.items()]
    fused.sort(key=lambda hit: (-hit.score, hit.doc_id))
    return fused[:limit]


class DenseRetriever:
    """Cosine retrieval over normalized Sentence Transformer embeddings."""

    def __init__(
        self,
        documents: list[tuple[str, str]],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        embedder=None,
    ):
        self.ids, self.texts = _validate_documents(documents)
        if embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as error:
                raise RuntimeError(
                    "Dense retrieval requires the optional package; install requirements-dense.txt"
                ) from error
            embedder = SentenceTransformer(model_name)
        self.embedder = embedder
        encoded = embedder.encode(self.texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        normalized = self._normalize_matrix(encoded, expected_rows=len(self.texts))
        self.dimensions = len(normalized[0])
        self.document_token_sets = [set(tokenize(text)) for text in self.texts]
        try:
            import numpy as np
        except ImportError:
            self._np = None
            self.embeddings = normalized
        else:
            self._np = np
            self.embeddings = np.asarray(normalized, dtype=np.float32)

    @staticmethod
    def _normalize_matrix(encoded, expected_rows: int) -> list[list[float]]:
        if hasattr(encoded, "tolist"):
            encoded = encoded.tolist()
        if not isinstance(encoded, (list, tuple)) or len(encoded) != expected_rows:
            raise ValueError("Embedder returned an unexpected number of document vectors")
        vectors = []
        dimensions = None
        for row in encoded:
            if hasattr(row, "tolist"):
                row = row.tolist()
            vector = [float(value) for value in row]
            if not vector or any(not math.isfinite(value) for value in vector):
                raise ValueError("Embeddings must be non-empty finite vectors")
            dimensions = dimensions or len(vector)
            if len(vector) != dimensions:
                raise ValueError("Embedding dimensions must be consistent")
            norm = math.sqrt(sum(value * value for value in vector))
            if norm == 0:
                raise ValueError("Embedding vectors must have non-zero length")
            vectors.append([value / norm for value in vector])
        return vectors

    @property
    def embedding_storage_bytes(self) -> int:
        if self._np is not None:
            return int(self.embeddings.nbytes)
        return sys.getsizeof(self.embeddings) + sum(
            sys.getsizeof(row) + sum(sys.getsizeof(value) for value in row)
            for row in self.embeddings
        )

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        limit = _validate_top_k(top_k)
        query_terms = set(tokenize(query))
        if not query_terms:
            return []
        encoded = self.embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        query_vectors = self._normalize_matrix(encoded, expected_rows=1)
        vector = query_vectors[0]
        if len(vector) != self.dimensions:
            raise ValueError("Query and document embedding dimensions do not match")
        if self._np is not None:
            scores = self.embeddings @ self._np.asarray(vector, dtype=self._np.float32)
        else:
            scores = [
                sum(left * right for left, right in zip(vector, document_vector))
                for document_vector in self.embeddings
            ]
        hits = []
        for doc_id, score, token_set in zip(self.ids, scores, self.document_token_sets):
            coverage = len(query_terms.intersection(token_set)) / len(query_terms)
            hits.append(RetrievalHit(doc_id, float(score), coverage))
        hits.sort(key=lambda hit: (-hit.score, hit.doc_id))
        return hits[:limit]


class HybridRetriever:
    """Fuse lexical and dense retrieval rankings with reciprocal rank fusion."""

    def __init__(self, lexical, dense, rank_constant: int = 60, weights: list[float] | None = None):
        self.lexical = lexical
        self.dense = dense
        self.rank_constant = rank_constant
        self.weights = weights

    def search(self, query: str, top_k: int = 5) -> list[RetrievalHit]:
        limit = _validate_top_k(top_k)
        candidate_limit = max(limit, 100)
        return reciprocal_rank_fusion(
            [
                self.lexical.search(query, candidate_limit),
                self.dense.search(query, candidate_limit),
            ],
            top_k=limit,
            rank_constant=self.rank_constant,
            weights=self.weights,
        )


class CrossEncoderReranker:
    """Optional pairwise reranker for a bounded candidate list."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        scorer=None,
        batch_size: int = 64,
    ):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if scorer is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as error:
                raise RuntimeError(
                    "Cross-encoder reranking requires the optional package; install requirements-dense.txt"
                ) from error
            scorer = CrossEncoder(model_name)
        self.scorer = scorer
        self.batch_size = batch_size

    def rerank(
        self, query: str, hits: list[RetrievalHit], document_texts: dict[str, str], top_k: int = 10
    ) -> list[RetrievalHit]:
        limit = _validate_top_k(top_k)
        if not isinstance(query, str):
            raise TypeError("Query text must be a string")
        if any(hit.doc_id not in document_texts for hit in hits):
            raise ValueError("Every reranked candidate must have document text")
        bounded_hits = hits[:100]
        pairs = [(query, document_texts[hit.doc_id]) for hit in bounded_hits]
        scores = self.scorer.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        if hasattr(scores, "tolist"):
            scores = scores.tolist()
        if len(scores) != len(bounded_hits):
            raise ValueError("Reranker returned an unexpected number of scores")
        ranked = [
            RetrievalHit(hit.doc_id, float(score), hit.query_term_coverage)
            for hit, score in zip(bounded_hits, scores)
        ]
        if any(not math.isfinite(hit.score) for hit in ranked):
            raise ValueError("Reranker scores must be finite")
        ranked.sort(key=lambda hit: (-hit.score, hit.doc_id))
        return ranked[:limit]
