"""Reproducible Hybrid RAG Ablation Benchmark (Recall@1, Recall@3, MRR@5, NDCG@5)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple

from .retrieval import Document, HybridRetriever


@dataclass(frozen=True)
class EvalMetrics:
    mode: str
    recall_at_1: float
    recall_at_3: float
    mrr_at_5: float
    ndcg_at_5: float


def build_benchmark_corpus() -> Tuple[List[Document], List[Tuple[str, str]]]:
    """Curated AI Infra & Multi-Agent RAG corpus with ground-truth relevant doc IDs."""
    docs = [
        Document(
            "doc-paged-attn",
            "PagedAttention Non-Contiguous KV Blocks",
            "PagedAttention partitions KV cache into fixed-size physical blocks mapped via a logical BlockTable, eliminating external fragmentation and enabling Copy-on-Write prefix sharing.",
        ),
        Document(
            "doc-chunked-prefill",
            "Chunked Prefill and Iteration-Level Scheduling",
            "Chunked prefill splits long prompts into bounded token budgets per step so ongoing decode tokens maintain low TPOT without prefill stalls.",
        ),
        Document(
            "doc-wavefront64",
            "HIP Wavefront-64 Kernel Porting on DCU",
            "Porting CUDA warp-32 reductions to ROCm HIP wavefront-64 requires adjusting shuffle masks, coalescing global loads, and removing shared-memory bank conflicts.",
        ),
        Document(
            "doc-moe-routing",
            "Sparse MoE Top-K Expert Routing and Load Balancing",
            "Mixture-of-Experts models like DeepSeek and Qwen-MoE route each token to top-K experts using softmax gating and auxiliary load-balancing loss to avoid expert overflow.",
        ),
        Document(
            "doc-rccl-deadlock",
            "Multi-GPU RCCL Collective Synchronization",
            "Missing HIP stream synchronization before collective all-reduce calls can cause multi-card RCCL deadlocks under high-concurrency serving.",
        ),
        Document(
            "doc-hybrid-rag",
            "Hybrid RAG with BM25 Dense RRF and Reranking",
            "Combining lexical Okapi BM25 with dense vector retrieval via Reciprocal Rank Fusion and cross-encoder reranking improves recall on exact identifiers and semantic queries.",
        ),
        Document(
            "doc-citation-verifier",
            "Citation Grounding and Polarity Conflict Verification",
            "Auditing declarative sentences for valid source citations, lexical overlap, and negation polarity consistency suppresses hallucinated claims in RAG outputs.",
        ),
        Document(
            "doc-tool-calling",
            "Tool Calling Bridge with Circuit Breakers",
            "Agent tool calling bridges enforce JSON schema validation, per-call timeout circuit breakers, and deterministic fallback handlers for reliable multi-step execution.",
        ),
        Document(
            "doc-tensorrt-edge",
            "TensorRT FP16 and INT8 Edge Inference on Jetson Orin",
            "Exporting perception models to ONNX and compiling fused TensorRT engines with C++ async buffers delivers real-time frame rates on power-constrained Jetson Orin hardware.",
        ),
        Document(
            "doc-rgbd-slam",
            "RGB-D 6D Pose Estimation and Visual SLAM",
            "Fusing calibrated RGB-D depth maps with visual SLAM improves 6D pose estimation accuracy under book-shelf occlusion and lighting shifts.",
        ),
        Document(
            "doc-ros-mutex",
            "Cloud-Edge ROS Multi-Client Control Mutex",
            "Lease-based mutual exclusion locks with device authentication prevent conflicting teleoperation commands when multiple operators connect to a robot.",
        ),
        Document(
            "doc-sm2-flashcards",
            "SM-2 Spaced Repetition Memory Scheduling",
            "The SuperMemo-2 algorithm adapts review intervals using ease factors derived from user recall quality ratings.",
        ),
    ]

    queries: List[Tuple[str, str]] = [
        ("eliminate fragmented memory via block table paging", "doc-paged-attn"),
        ("splitting long prompts into bounded chunks to keep decode fast", "doc-chunked-prefill"),
        ("migrating cuda warp 32 shuffles to wavefront 64", "doc-wavefront64"),
        ("routing sparse tokens to experts with balance loss", "doc-moe-routing"),
        ("collective allreduce deadlock from missing stream sync", "doc-rccl-deadlock"),
        ("combining lexical search and vector embeddings via rank fusion", "doc-hybrid-rag"),
        ("auditing citations lexical overlap and polarity conflicts to suppress hallucinations", "doc-citation-verifier"),
        ("enforcing schema checks and timeout fallbacks in agent plugins", "doc-tool-calling"),
        ("quantized fused onnx inference on jetson hardware", "doc-tensorrt-edge"),
        ("fusing depth maps with slam for occluded 6d pose", "doc-rgbd-slam"),
        ("preventing conflicting teleop commands with lease locks", "doc-ros-mutex"),
        ("scheduling memory review intervals with ease factors", "doc-sm2-flashcards"),
    ]
    return docs, queries


def run_ablation_benchmark() -> List[EvalMetrics]:
    docs, queries = build_benchmark_corpus()
    retriever = HybridRetriever(docs)
    results: List[EvalMetrics] = []

    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        r1 = 0.0
        r3 = 0.0
        mrr = 0.0
        ndcg = 0.0
        for q, expected_id in queries:
            hits = retriever.search(q, top_k=5, mode=mode)
            ids = [h.doc.doc_id for h in hits]
            if expected_id in ids[:1]:
                r1 += 1.0
            if expected_id in ids[:3]:
                r3 += 1.0
            if expected_id in ids:
                rank = ids.index(expected_id) + 1
                mrr += 1.0 / rank
                ndcg += 1.0 / math.log2(rank + 1.0)
        n = len(queries)
        results.append(
            EvalMetrics(
                mode=mode,
                recall_at_1=r1 / n,
                recall_at_3=r3 / n,
                mrr_at_5=mrr / n,
                ndcg_at_5=ndcg / n,
            )
        )
    return results


def format_markdown_table(results: Sequence[EvalMetrics]) -> str:
    lines = [
        "| Retrieval Mode | Recall@1 | Recall@3 | MRR@5 | NDCG@5 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r.mode}` | {r.recall_at_1*100:.1f}% | {r.recall_at_3*100:.1f}% | {r.mrr_at_5:.3f} | {r.ndcg_at_5:.3f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_markdown_table(run_ablation_benchmark()))
