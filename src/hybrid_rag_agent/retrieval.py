"""Hybrid Retrieval Engine: Okapi BM25 + Dense Vector + Reciprocal Rank Fusion (RRF) + Rerank."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import math
import re
from typing import Callable, Dict, Iterable, List, Sequence, Tuple


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    content: str
    metadata: Dict[str, str] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return f"{self.title} {self.content}"


@dataclass(frozen=True)
class RetrievalHit:
    doc: Document
    score: float
    source: str


class BM25Index:
    """Okapi BM25 lexical retriever."""

    def __init__(self, documents: Sequence[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self._doc_tokens: List[List[str]] = [tokenize(d.full_text) for d in self.documents]
        self._doc_freqs: List[Counter[str]] = [Counter(toks) for toks in self._doc_tokens]
        self._doc_lens: List[int] = [len(toks) for toks in self._doc_tokens]
        self._avgdl: float = (
            sum(self._doc_lens) / len(self._doc_lens) if self._doc_lens else 0.0
        )

        df: Counter[str] = Counter()
        for freq in self._doc_freqs:
            for term in freq:
                df[term] += 1

        n_docs = len(self.documents)
        self._idf: Dict[str, float] = {
            term: math.log(1.0 + (n_docs - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    def search(self, query: str, top_k: int = 5) -> List[RetrievalHit]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.documents:
            return []

        scored: List[Tuple[float, int]] = []
        for idx, freq in enumerate(self._doc_freqs):
            dl = self._doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                tf = freq.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-9)))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            RetrievalHit(doc=self.documents[idx], score=score, source="bm25")
            for score, idx in scored[:top_k]
        ]


def default_char_ngram_embedder(text: str, dim: int = 256) -> List[float]:
    """Deterministic subword + character n-gram dense projection (zero external weights).

    Captures morphological similarity, acronyms, and partial word overlap that exact BM25 misses.
    Replaceable with any production embedding model (OpenAI, BGE, E5) via `embed_fn`.
    """
    vec = [0.0] * dim
    norm_text = f" {text.lower()} "
    tokens = tokenize(text)

    # Character 3-grams and 4-grams capture stems/typos/subwords (e.g., 'quantize' <-> 'quantization')
    features: List[Tuple[str, float]] = []
    for n in (3, 4):
        for i in range(max(0, len(norm_text) - n + 1)):
            features.append((f"c{n}:{norm_text[i:i+n]}", 1.0))
    for tok in tokens:
        features.append((f"w:{tok}", 1.5))
        if len(tok) >= 5:
            features.append((f"p:{tok[:5]}", 1.2))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest[:4], "little")
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[h % dim] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        inv = 1.0 / norm
        vec = [v * inv for v in vec]
    return vec


class DenseIndex:
    """Cosine-similarity dense vector retriever with pluggable embedding function."""

    def __init__(
        self,
        documents: Sequence[Document],
        embed_fn: Callable[[str], List[float]] = default_char_ngram_embedder,
    ) -> None:
        self.documents = list(documents)
        self.embed_fn = embed_fn
        self._vectors = [self.embed_fn(d.full_text) for d in self.documents]

    def search(self, query: str, top_k: int = 5) -> List[RetrievalHit]:
        if not self.documents:
            return []
        q_vec = self.embed_fn(query)
        scored: List[Tuple[float, int]] = []
        for idx, d_vec in enumerate(self._vectors):
            sim = sum(a * b for a, b in zip(q_vec, d_vec))
            scored.append((sim, idx))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            RetrievalHit(doc=self.documents[idx], score=score, source="dense")
            for score, idx in scored[:top_k]
        ]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievalHit]],
    k: int = 60,
    top_k: int = 5,
    weights: Sequence[float] | None = None,
) -> List[RetrievalHit]:
    """Fuse multiple ranked lists using Weighted Reciprocal Rank Fusion."""
    w_list = list(weights) if weights is not None else [1.0] * len(rankings)
    scores: Dict[str, float] = {}
    doc_map: Dict[str, Document] = {}
    for w, ranking in zip(w_list, rankings):
        for rank, hit in enumerate(ranking, start=1):
            doc_id = hit.doc.doc_id
            doc_map[doc_id] = hit.doc
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank)

    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [
        RetrievalHit(doc=doc_map[doc_id], score=score, source="rrf")
        for doc_id, score in ordered
    ]


class CrossFeatureReranker:
    """Lightweight cross-encoder style reranker combining IDF-weighted coverage, title match, and bigram proximity."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievalHit],
        top_k: int = 5,
        idf_map: Dict[str, float] | None = None,
    ) -> List[RetrievalHit]:
        q_tokens = tokenize(query)
        q_set = set(q_tokens)
        q_bigrams = set(zip(q_tokens, q_tokens[1:])) if len(q_tokens) >= 2 else set()
        total_idf = sum((idf_map.get(t, 1.0) if idf_map else 1.0) for t in q_set) or 1.0

        rescored: List[RetrievalHit] = []
        for hit in candidates:
            title_tokens = set(tokenize(hit.doc.title))
            body_tokens = tokenize(hit.doc.content)
            body_set = set(body_tokens)
            body_bigrams = (
                set(zip(body_tokens, body_tokens[1:])) if len(body_tokens) >= 2 else set()
            )

            matched = q_set & (title_tokens | body_set)
            idf_cov = sum((idf_map.get(t, 1.0) if idf_map else 1.0) for t in matched) / total_idf
            title_idf = sum((idf_map.get(t, 1.0) if idf_map else 1.0) for t in (q_set & title_tokens)) / total_idf
            bigram_hit = (
                len(q_bigrams & body_bigrams) / max(len(q_bigrams), 1)
                if q_bigrams
                else 0.0
            )
            # Preserve strong retrieval rank prior while boosting IDF-weighted lexical/title/phrase alignment
            final_score = hit.score * 45.0 + 0.35 * idf_cov + 0.30 * title_idf + 0.20 * bigram_hit
            rescored.append(RetrievalHit(doc=hit.doc, score=final_score, source="rerank"))

        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored[:top_k]


class HybridRetriever:
    """Unified interface supporting bm25, dense, hybrid (Weighted RRF), and hybrid+rerank modes."""

    def __init__(
        self,
        documents: Iterable[Document],
        embed_fn: Callable[[str], List[float]] = default_char_ngram_embedder,
        bm25_weight: float = 0.8,
        dense_weight: float = 0.2,
    ) -> None:
        self.documents = list(documents)
        self.bm25 = BM25Index(self.documents)
        self.dense = DenseIndex(self.documents, embed_fn=embed_fn)
        self.reranker = CrossFeatureReranker()
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

    def search(
        self, query: str, *, top_k: int = 5, mode: str = "hybrid_rerank"
    ) -> List[RetrievalHit]:
        if mode == "bm25":
            return self.bm25.search(query, top_k=top_k)
        if mode == "dense":
            return self.dense.search(query, top_k=top_k)

        pool_k = max(top_k * 3, 20)
        bm25_hits = self.bm25.search(query, top_k=pool_k)
        dense_hits = self.dense.search(query, top_k=pool_k)
        fused = reciprocal_rank_fusion(
            [bm25_hits, dense_hits],
            k=60,
            top_k=pool_k,
            weights=[self.bm25_weight, self.dense_weight],
        )
        if mode == "hybrid":
            return fused[:top_k]
        if mode == "hybrid_rerank":
            return self.reranker.rerank(query, fused, top_k=top_k, idf_map=self.bm25._idf)
        raise ValueError(f"Unsupported retrieval mode: {mode}")
