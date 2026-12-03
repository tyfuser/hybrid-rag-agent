"""Hybrid Retrieval Engine: Okapi BM25 + Dense Vector (PureTorchBGE or HashEmbedder) + Weighted RRF + Rerank."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_BASIC_WP_RE = re.compile(r"[a-z0-9]+|[^\s\w]")
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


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


class HashEmbedder:
    """Offline CI fallback: deterministic subword + character n-gram dense projection (zero external weights).

    Captures morphological similarity, acronyms, and partial word overlap without requiring PyTorch.
    For production neural retrieval, use `PureTorchBGE` (via `build_default_embedder` or `HYBRID_RAG_BGE_DIR`).
    """

    embedder_mode: str = "offline-hash-fallback"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def __call__(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        norm_text = f" {text.lower()} "
        tokens = tokenize(text)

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
            vec[h % self.dim] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            inv = 1.0 / norm
            vec = [v * inv for v in vec]
        return vec


def default_char_ngram_embedder(text: str, dim: int = 256) -> List[float]:
    """Backward-compatible alias for `HashEmbedder` offline CI fallback."""
    return HashEmbedder(dim=dim)(text)


default_char_ngram_embedder.embedder_mode = "offline-hash-fallback"  # type: ignore[attr-defined]


class WordPieceTokenizer:
    """Minimal BERT WordPiece tokenizer reading HuggingFace `vocab.txt`."""

    def __init__(self, vocab_path: Path) -> None:
        self.vocab: Dict[str, int] = {}
        with open(vocab_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                self.vocab[line.rstrip("\r\n")] = idx
        self.cls_id = self.vocab["[CLS]"]
        self.sep_id = self.vocab["[SEP]"]
        self.unk_id = self.vocab["[UNK]"]
        self.pad_id = self.vocab["[PAD]"]

    def encode(self, text: str, max_len: int = 256) -> List[int]:
        ids = [self.cls_id]
        for word in _BASIC_WP_RE.findall(text.lower()):
            if word in self.vocab:
                ids.append(self.vocab[word])
            else:
                start = 0
                sub_ids: List[int] = []
                bad = False
                while start < len(word):
                    end = len(word)
                    found = None
                    while start < end:
                        piece = word[start:end] if start == 0 else f"##{word[start:end]}"
                        if piece in self.vocab:
                            found = self.vocab[piece]
                            break
                        end -= 1
                    if found is None:
                        bad = True
                        break
                    sub_ids.append(found)
                    start = end
                ids.extend([self.unk_id] if bad else sub_ids)
            if len(ids) >= max_len - 1:
                break
        ids = ids[: max_len - 1] + [self.sep_id]
        return ids


class PureTorchBGE:
    """Zero-transformers pure-PyTorch inference for `BAAI/bge-small-en-v1.5` (BERT encoder).

    Lazily imports `torch`, `safetensors`, and `numpy` so environments without neural
    dependencies can still import `hybrid_rag_agent.retrieval` cleanly.
    """

    embedder_mode: str = "bge-small-en-v1.5"

    def __init__(self, model_dir: str | Path, device: Any = None) -> None:
        import torch
        from safetensors import safe_open

        self._torch = torch
        model_path = Path(model_dir)
        if device is None:
            if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                device = torch.device("mps")
            elif torch.cuda.is_available():
                device = torch.device("cuda")
            else:
                device = torch.device("cpu")
        self.device = device
        self.tok = WordPieceTokenizer(model_path / "vocab.txt")
        with open(model_path / "config.json", "r", encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.n_layers = int(self.cfg["num_hidden_layers"])
        self.n_heads = int(self.cfg["num_attention_heads"])
        self.hidden = int(self.cfg["hidden_size"])
        self.head_dim = self.hidden // self.n_heads
        self.eps = float(self.cfg["layer_norm_eps"])

        self.w: Dict[str, Any] = {}
        with safe_open(model_path / "model.safetensors", framework="pt") as sf:
            for k in sf.keys():
                self.w[k] = sf.get_tensor(k).to(device=self.device, dtype=torch.float32)

    def encode_batch(self, texts: Sequence[str], batch_size: int = 64, max_len: int = 256) -> Any:
        import numpy as np
        import torch
        import torch.nn.functional as F

        out_vecs: List[Any] = []
        w = self.w
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch_ids = [self.tok.encode(t, max_len=max_len) for t in texts[start : start + batch_size]]
                max_t = max(len(x) for x in batch_ids)
                bsz = len(batch_ids)
                input_ids = torch.full((bsz, max_t), self.tok.pad_id, dtype=torch.long, device=self.device)
                attn_mask = torch.zeros((bsz, max_t), dtype=torch.float32, device=self.device)
                for i, seq in enumerate(batch_ids):
                    input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)
                    attn_mask[i, : len(seq)] = 1.0

                pos_ids = torch.arange(max_t, dtype=torch.long, device=self.device).unsqueeze(0)
                x = (
                    w["embeddings.word_embeddings.weight"][input_ids]
                    + w["embeddings.position_embeddings.weight"][pos_ids]
                    + w["embeddings.token_type_embeddings.weight"][0]
                )
                x = F.layer_norm(
                    x,
                    (self.hidden,),
                    w["embeddings.LayerNorm.weight"],
                    w["embeddings.LayerNorm.bias"],
                    self.eps,
                )

                ext_mask = (1.0 - attn_mask).unsqueeze(1).unsqueeze(2) * -1e9
                for layer_idx in range(self.n_layers):
                    p = f"encoder.layer.{layer_idx}"
                    q = F.linear(x, w[f"{p}.attention.self.query.weight"], w[f"{p}.attention.self.query.bias"])
                    k = F.linear(x, w[f"{p}.attention.self.key.weight"], w[f"{p}.attention.self.key.bias"])
                    v = F.linear(x, w[f"{p}.attention.self.value.weight"], w[f"{p}.attention.self.value.bias"])

                    q = q.view(bsz, max_t, self.n_heads, self.head_dim).transpose(1, 2)
                    k = k.view(bsz, max_t, self.n_heads, self.head_dim).transpose(1, 2)
                    v = v.view(bsz, max_t, self.n_heads, self.head_dim).transpose(1, 2)

                    scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim) + ext_mask
                    probs = F.softmax(scores, dim=-1)
                    ctx = (probs @ v).transpose(1, 2).contiguous().view(bsz, max_t, self.hidden)
                    attn_out = F.linear(
                        ctx,
                        w[f"{p}.attention.output.dense.weight"],
                        w[f"{p}.attention.output.dense.bias"],
                    )
                    x = F.layer_norm(
                        x + attn_out,
                        (self.hidden,),
                        w[f"{p}.attention.output.LayerNorm.weight"],
                        w[f"{p}.attention.output.LayerNorm.bias"],
                        self.eps,
                    )

                    inter = F.gelu(
                        F.linear(x, w[f"{p}.intermediate.dense.weight"], w[f"{p}.intermediate.dense.bias"])
                    )
                    out = F.linear(inter, w[f"{p}.output.dense.weight"], w[f"{p}.output.dense.bias"])
                    x = F.layer_norm(
                        x + out,
                        (self.hidden,),
                        w[f"{p}.output.LayerNorm.weight"],
                        w[f"{p}.output.LayerNorm.bias"],
                        self.eps,
                    )

                cls_emb = F.normalize(x[:, 0, :], p=2, dim=-1)
                out_vecs.append(cls_emb.cpu().numpy())
        return np.vstack(out_vecs)

    def __call__(self, text: str) -> List[float]:
        vec = self.encode_batch([text], batch_size=1, max_len=256)[0]
        return [float(x) for x in vec.tolist()]

    def encode_query(self, query: str) -> List[float]:
        return self(f"{_BGE_QUERY_PREFIX}{query}")


def build_default_embedder(
    model_dir: str | Path | None = None,
) -> Tuple[Callable[[str], List[float]], str]:
    """Build the default dense embedder and explicitly report its mode.

    Uses `PureTorchBGE` (`"bge-small-en-v1.5"`) when a valid local BGE model directory is
    supplied via `model_dir` or `HYBRID_RAG_BGE_DIR` (and PyTorch + safetensors are installed);
    otherwise falls back to `HashEmbedder` (`"offline-hash-fallback"`).
    """
    raw_dir = model_dir if model_dir is not None else os.environ.get("HYBRID_RAG_BGE_DIR")
    if raw_dir:
        path = Path(raw_dir)
        required = (path / "model.safetensors", path / "config.json", path / "vocab.txt")
        if all(p.is_file() for p in required):
            try:
                bge = PureTorchBGE(path)
                return bge, bge.embedder_mode
            except ImportError:
                pass
    fallback = HashEmbedder()
    return fallback, fallback.embedder_mode


class DenseIndex:
    """Cosine-similarity dense vector retriever with pluggable embedding function."""

    def __init__(
        self,
        documents: Sequence[Document],
        embed_fn: Optional[Callable[[str], List[float]]] = None,
    ) -> None:
        self.documents = list(documents)
        if embed_fn is None:
            embed_fn, mode = build_default_embedder()
            self.embedder_mode = mode
        else:
            self.embedder_mode = getattr(embed_fn, "embedder_mode", "custom")
        self.embed_fn = embed_fn
        encode_batch = getattr(self.embed_fn, "encode_batch", None)
        if self.documents and callable(encode_batch):
            batch_vecs = encode_batch([d.full_text for d in self.documents])
            self._vectors = [
                [float(x) for x in (v.tolist() if hasattr(v, "tolist") else v)]
                for v in batch_vecs
            ]
        else:
            self._vectors = [self.embed_fn(d.full_text) for d in self.documents]

    def search(self, query: str, top_k: int = 5) -> List[RetrievalHit]:
        if not self.documents:
            return []
        encode_query = getattr(self.embed_fn, "encode_query", None)
        q_vec = encode_query(query) if callable(encode_query) else self.embed_fn(query)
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
        embed_fn: Optional[Callable[[str], List[float]]] = None,
        bm25_weight: Optional[float] = None,
        dense_weight: Optional[float] = None,
        model_dir: str | Path | None = None,
    ) -> None:
        self.documents = list(documents)
        if embed_fn is None:
            embed_fn, embedder_mode = build_default_embedder(model_dir=model_dir)
        else:
            embedder_mode = getattr(embed_fn, "embedder_mode", "custom")
        self.embedder_mode = embedder_mode
        if bm25_weight is None:
            bm25_weight = 0.45 if embedder_mode == "bge-small-en-v1.5" else 0.8
        if dense_weight is None:
            dense_weight = 0.55 if embedder_mode == "bge-small-en-v1.5" else 0.2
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
