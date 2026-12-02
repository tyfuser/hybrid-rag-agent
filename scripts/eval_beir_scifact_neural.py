#!/usr/bin/env python3
"""Evaluate Hybrid RAG on official BEIR SciFact (5,183 abstracts, 300 test queries)
using real BAAI/bge-small-en-v1.5 neural dense embeddings (pure PyTorch + safetensors,
accelerated on MPS/CUDA/CPU) combined with Okapi BM25, RRF, and IDF Reranking.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import time
from typing import Dict, List, Set

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from hybrid_rag_agent.retrieval import BM25Index, CrossFeatureReranker, Document, RetrievalHit, reciprocal_rank_fusion


_BASIC_RE = re.compile(r"[a-z0-9]+|[^\s\w]")


class WordPieceTokenizer:
    """Minimal BERT WordPiece tokenizer reading HuggingFace vocab.txt."""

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
        for word in _BASIC_RE.findall(text.lower()):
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
    """Zero-transformers PyTorch inference for BAAI/bge-small-en-v1.5 (BERT encoder)."""

    def __init__(self, model_dir: Path, device: torch.device) -> None:
        self.device = device
        self.tok = WordPieceTokenizer(model_dir / "vocab.txt")
        with open(model_dir / "config.json", "r", encoding="utf-8") as f:
            self.cfg = json.load(f)
        self.n_layers = self.cfg["num_hidden_layers"]
        self.n_heads = self.cfg["num_attention_heads"]
        self.hidden = self.cfg["hidden_size"]
        self.head_dim = self.hidden // self.n_heads
        self.eps = self.cfg["layer_norm_eps"]

        self.w: Dict[str, torch.Tensor] = {}
        with safe_open(model_dir / "model.safetensors", framework="pt") as sf:
            for k in sf.keys():
                self.w[k] = sf.get_tensor(k).to(device=device, dtype=torch.float32)

    @torch.inference_mode()
    def encode_batch(self, texts: List[str], batch_size: int = 64, max_len: int = 256) -> np.ndarray:
        out_vecs: List[np.ndarray] = []
        w = self.w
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
            x = F.layer_norm(x, (self.hidden,), w["embeddings.LayerNorm.weight"], w["embeddings.LayerNorm.bias"], self.eps)

            # Additive mask: [B, 1, 1, T]
            ext_mask = (1.0 - attn_mask).unsqueeze(1).unsqueeze(2) * -1e9

            for l in range(self.n_layers):
                p = f"encoder.layer.{l}"
                q = F.linear(x, w[f"{p}.attention.self.query.weight"], w[f"{p}.attention.self.query.bias"])
                k = F.linear(x, w[f"{p}.attention.self.key.weight"], w[f"{p}.attention.self.key.bias"])
                v = F.linear(x, w[f"{p}.attention.self.value.weight"], w[f"{p}.attention.self.value.bias"])

                q = q.view(bsz, max_t, self.n_heads, self.head_dim).transpose(1, 2)
                k = k.view(bsz, max_t, self.n_heads, self.head_dim).transpose(1, 2)
                v = v.view(bsz, max_t, self.n_heads, self.head_dim).transpose(1, 2)

                scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim) + ext_mask
                probs = F.softmax(scores, dim=-1)
                ctx = (probs @ v).transpose(1, 2).contiguous().view(bsz, max_t, self.hidden)
                attn_out = F.linear(ctx, w[f"{p}.attention.output.dense.weight"], w[f"{p}.attention.output.dense.bias"])
                x = F.layer_norm(
                    x + attn_out,
                    (self.hidden,),
                    w[f"{p}.attention.output.LayerNorm.weight"],
                    w[f"{p}.attention.output.LayerNorm.bias"],
                    self.eps,
                )

                inter = F.gelu(F.linear(x, w[f"{p}.intermediate.dense.weight"], w[f"{p}.intermediate.dense.bias"]))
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


def score_rankings(rankings: Dict[str, List[str]], qrels: Dict[str, Set[str]]):
    r1 = r5 = r10 = mrr10 = ndcg10 = 0.0
    n = len(qrels)
    for qid, rel_ids in qrels.items():
        ranked = rankings[qid]
        if any(d in rel_ids for d in ranked[:1]):
            r1 += 1.0
        if any(d in rel_ids for d in ranked[:5]):
            r5 += 1.0
        if any(d in rel_ids for d in ranked[:10]):
            r10 += 1.0
        for rank, did in enumerate(ranked[:10], start=1):
            if did in rel_ids:
                mrr10 += 1.0 / rank
                break
        dcg = sum(1.0 / math.log2(rank + 1.0) for rank, did in enumerate(ranked[:10], start=1) if did in rel_ids)
        idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(len(rel_ids), 10) + 1))
        ndcg10 += dcg / idcg if idcg > 0 else 0.0
    return r1 / n * 100.0, r5 / n * 100.0, r10 / n * 100.0, mrr10 / n, ndcg10 / n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scifact-dir", type=Path, required=True)
    parser.add_argument("--bge-dir", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running BAAI/bge-small-en-v1.5 on device={device}")

    docs: List[Document] = []
    with open(args.scifact_dir / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            docs.append(Document(doc_id=str(row["_id"]), title=row.get("title", ""), content=row.get("text", "")))

    queries: Dict[str, str] = {}
    with open(args.scifact_dir / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = row["text"]

    qrels: Dict[str, Set[str]] = defaultdict(set)
    with open(args.scifact_dir / "qrels" / "test.tsv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels[str(row["query-id"])].add(str(row["corpus-id"]))

    t0 = time.perf_counter()
    bm25 = BM25Index(docs)
    reranker = CrossFeatureReranker()
    bge = PureTorchBGE(args.bge_dir, device)

    doc_texts = [f"{d.title}. {d.content}" for d in docs]
    doc_embs = bge.encode_batch(doc_texts, batch_size=64, max_len=256)
    qids = list(qrels.keys())
    # BGE v1.5 recommended query instruction prefix
    q_texts = [f"Represent this sentence for searching relevant passages: {queries[qid]}" for qid in qids]
    q_embs = bge.encode_batch(q_texts, batch_size=64, max_len=128)
    print(f"Encoded {len(docs)} abstracts + {len(qids)} queries in {time.perf_counter() - t0:.1f}s\n")

    sims = q_embs @ doc_embs.T  # [Q, D]
    bm25_ranks, dense_ranks, hybrid_ranks, rerank_ranks = {}, {}, {}, {}

    for idx, qid in enumerate(qids):
        qtext = queries[qid]
        b_hits = bm25.search(qtext, top_k=30)
        top_d_idx = np.argpartition(-sims[idx], 30)[:30]
        top_d_idx = top_d_idx[np.argsort(-sims[idx][top_d_idx])]
        d_hits = [RetrievalHit(doc=docs[i], score=float(sims[idx, i]), source="bge") for i in top_d_idx]

        fused = reciprocal_rank_fusion([b_hits, d_hits], k=60, top_k=30, weights=[0.45, 0.55])
        reranked = reranker.rerank(qtext, fused, top_k=10, idf_map=bm25._idf)

        bm25_ranks[qid] = [h.doc.doc_id for h in b_hits[:10]]
        dense_ranks[qid] = [h.doc.doc_id for h in d_hits[:10]]
        hybrid_ranks[qid] = [h.doc.doc_id for h in fused[:10]]
        rerank_ranks[qid] = [h.doc.doc_id for h in reranked[:10]]

    print("| Retrieval Mode (BEIR SciFact · 5,183 abstracts · 300 queries) | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for label, rk in [
        ("`bm25` (Okapi BM25)", bm25_ranks),
        ("`dense` (`BAAI/bge-small-en-v1.5`)", dense_ranks),
        ("`hybrid` (BM25 + BGE-small Weighted RRF)", hybrid_ranks),
        ("`hybrid_rerank` (BM25 + BGE-small + IDF Rerank)", rerank_ranks),
    ]:
        r1, r5, r10, mrr, ndcg = score_rankings(rk, qrels)
        print(f"| {label} | {r1:.1f}% | {r5:.1f}% | {r10:.1f}% | {mrr:.4f} | {ndcg:.4f} |")


if __name__ == "__main__":
    main()
