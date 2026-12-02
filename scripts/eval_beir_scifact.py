#!/usr/bin/env python3
"""Run reproducible Hybrid RAG ablation benchmark on the real public BEIR SciFact dataset
(5,183 scientific paper abstracts, 300 biomedical test queries, official qrels).

Measures Recall@1, Recall@5, Recall@10, MRR@10, and NDCG@10 across:
  - bm25
  - dense
  - hybrid (BM25 + Dense + RRF)
  - hybrid_rerank (BM25 + Dense + RRF + Cross-Feature Reranker)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Set

from hybrid_rag_agent.retrieval import Document, HybridRetriever


def load_beir_scifact(scifact_dir: Path):
    docs: List[Document] = []
    with open(scifact_dir / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            docs.append(Document(doc_id=str(row["_id"]), title=row.get("title", ""), content=row.get("text", "")))

    queries: Dict[str, str] = {}
    with open(scifact_dir / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[str(row["_id"])] = row["text"]

    qrels: Dict[str, Set[str]] = defaultdict(set)
    with open(scifact_dir / "qrels" / "test.tsv", "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if int(row["score"]) > 0:
                qrels[str(row["query-id"])].add(str(row["corpus-id"]))

    return docs, queries, qrels


def evaluate_mode(retriever: HybridRetriever, queries: Dict[str, str], qrels: Dict[str, Set[str]], mode: str):
    t0 = time.perf_counter()
    r1 = r5 = r10 = mrr10 = ndcg10 = 0.0
    n = len(qrels)

    for qid, rel_ids in qrels.items():
        qtext = queries[qid]
        hits = retriever.search(qtext, top_k=10, mode=mode)
        ranked_ids = [h.doc.doc_id for h in hits]

        if any(d in rel_ids for d in ranked_ids[:1]):
            r1 += 1.0
        if any(d in rel_ids for d in ranked_ids[:5]):
            r5 += 1.0
        if any(d in rel_ids for d in ranked_ids[:10]):
            r10 += 1.0

        for rank, did in enumerate(ranked_ids[:10], start=1):
            if did in rel_ids:
                mrr10 += 1.0 / rank
                break

        dcg = 0.0
        for rank, did in enumerate(ranked_ids[:10], start=1):
            if did in rel_ids:
                dcg += 1.0 / math.log2(rank + 1.0)
        ideal_k = min(len(rel_ids), 10)
        idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, ideal_k + 1))
        ndcg10 += (dcg / idcg) if idcg > 0 else 0.0

    elapsed_s = time.perf_counter() - t0
    return {
        "mode": mode,
        "r1": r1 / n * 100.0,
        "r5": r5 / n * 100.0,
        "r10": r10 / n * 100.0,
        "mrr10": mrr10 / n,
        "ndcg10": ndcg10 / n,
        "qps": n / max(elapsed_s, 1e-6),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scifact-dir", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    docs, queries, qrels = load_beir_scifact(args.scifact_dir)
    retriever = HybridRetriever(docs)
    print(f"Indexed {len(docs)} BEIR SciFact abstracts ({len(qrels)} test queries) in {time.perf_counter() - t0:.2f}s\n")

    print("| Retrieval Mode | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | QPS |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        res = evaluate_mode(retriever, queries, qrels, mode)
        print(
            f"| `{res['mode']}` | {res['r1']:.1f}% | {res['r5']:.1f}% | {res['r10']:.1f}% | "
            f"{res['mrr10']:.4f} | {res['ndcg10']:.4f} | {res['qps']:.1f} |"
        )


if __name__ == "__main__":
    main()
