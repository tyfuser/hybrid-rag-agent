<div align="center">

# hybrid-rag-agent

**An end-to-end, citation-verified Multi-Agent + Hybrid RAG framework — with a built-in Live Web Console and real BEIR SciFact benchmarks.**

[![CI](https://github.com/tyfuser/hybrid-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/tyfuser/hybrid-rag-agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](src/hybrid_rag_agent/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

[Why This Exists](#why-this-exists-in-plain-english) · [Architecture](#architecture) · [BEIR SciFact Benchmark](#real-world-benchmark-beir-scifact-5183-scientific-abstracts--300-test-queries) · [Quick Start](#quick-start)

</div>

---

## Why This Exists (In Plain English / 一句话看懂)

Standard RAG demos fail in real products for three reasons: (1) pure vector search misses exact technical terms/IDs while pure keyword search misses paraphrases; (2) hung external tools block the entire server; and (3) LLMs fabricate citations that aren't in the retrieved context.

**`hybrid-rag-agent`** solves all three in a clean, zero-bloat end-to-end stack:
- **Best of Both Worlds Retrieval:** Combines **Okapi BM25** (exact keywords) + **Neural Dense Embeddings (`BAAI/bge-small-en-v1.5`)** via **Weighted RRF + IDF Reranking** — reaching **83.7% Recall@10** and **78.7% Recall@5** on 5,183 real scientific abstracts (BEIR SciFact).
- **Non-Blocking Tool Circuit-Breaker:** Every tool call is guarded by parameter validation, strict wall-clock timeouts (returns immediately with fallback even if a downstream RPC hangs), and latency tracking.
- **Citation Hallucination Guard + Live Web Console:** Streams all 4 stages (`Planner → Retrieval → Tool Calling → Verification`) live to **`http://localhost:8081`** and flags any fabricated `[doc_id]` citation automatically.

### Core Modules

- **Hybrid Retrieval (`retrieval.py`)**: Combines from-scratch **Okapi BM25** lexical search, pluggable **Dense Vector** retrieval, **Reciprocal Rank Fusion (RRF)**, and **Cross-Feature Reranking**.
- **Controlled Tool-Calling Bridge (`tools.py`)**: Enforces required-parameter schema validation, per-tool **timeout circuit-breaking**, latency telemetry, and deterministic **fallback handlers** — including built-in quantitative calculators (`kv_cache_memory_estimator`, `lesion_volume_calculator`).
- **4-Stage Closed-Loop Multi-Agent Orchestrator (`agent.py`)**: `Planner -> Hybrid Retriever -> Tool Executor -> Citation Grounding Verifier` (`audit_citations`), catching unsupported/hallucinated references and emitting structured streaming events (`plan`, `retrieval`, `tool_call`, `verification`, `answer`).
- **Zero-Dependency SSE Streaming Server (`server.py`)**: `POST /v1/agent/stream` (`text/event-stream`), `GET /v1/tools`, and `GET /health`.
- **Reproducible Ablation Evaluation Harness (`eval.py`)**: Measures `Recall@1`, `Recall@3`, `MRR@5`, and `NDCG@5` across `bm25`, `dense`, `hybrid`, and `hybrid_rerank`.

---

## Architecture

```mermaid
flowchart LR
    Q["User Query"] --> P["1. Planner"]
    P --> R["2. Hybrid Retriever\n(BM25 + Dense + RRF + Rerank)"]
    P --> T["3. Tool Registry\n(Schema · Timeout · Fallback)"]
    R --> V["4. Citation Verifier\n(Grounding Score Audit)"]
    T --> V
    V --> Out["Grounded Answer + Stream Events"]
```

---

## Real-World Benchmark: BEIR SciFact (5,183 Scientific Abstracts · 300 Test Queries)

### 1. Neural Dense (`BAAI/bge-small-en-v1.5`) + BM25 Hybrid Ablation
Reproduced via [`scripts/eval_beir_scifact_neural.py`](scripts/eval_beir_scifact_neural.py) (zero-`transformers` pure-PyTorch WordPiece + BERT encoder running on Apple Silicon MPS, 5,183 abstracts + 300 queries encoded in 70.7s):

| Retrieval Mode | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `bm25` (Okapi BM25 from scratch) | 52.3% | 72.0% | 78.3% | 0.6090 | 0.6434 |
| `dense` (`BAAI/bge-small-en-v1.5`) | **60.0%** | 76.7% | 83.0% | **0.6727** | **0.7022** |
| **`hybrid` (BM25 + BGE-small Weighted RRF)** | 56.3% | **78.7%** | 83.3% | 0.6599 | 0.6947 |
| **`hybrid_rerank` (BM25 + BGE-small + IDF Rerank)** | 58.3% | 77.3% | **83.7%** | 0.6635 | 0.6980 |

Key takeaways:
- **Hybrid RRF** outperforms both pure BM25 (`+6.7%`) and pure neural `BGE-small` (`+2.0%`) on **`Recall@5` (`78.7%`)**, while **Hybrid + IDF Rerank** achieves the highest **`Recall@10` (`83.7%`, `+5.4%` over BM25)** — critical for downstream LLM readers where missing evidence in Top-10 caps answer faithfulness.

### 2. Zero-Weight Fallback Ablation (Why Naive 1:1 RRF Fails)
Reproduced via [`scripts/eval_beir_scifact.py`](scripts/eval_beir_scifact.py) (zero external weights):
- Unweighted 1:1 RRF regresses `NDCG@10` from `0.6434` to `0.5535` when fusing a weak zero-weight dense retriever (`0.3623`) with BM25; switching to **Weighted RRF (`0.8 / 0.2`) + IDF Rerank** recovers `+6.75` NDCG@10 (`0.6255`) and beats pure BM25 on `Recall@5` (`73.0%` vs `72.0%`).

---

## Quick Start

```bash
# Run unit & integration tests
PYTHONPATH=src pytest -v

# Run the retrieval ablation benchmark
PYTHONPATH=src python -m hybrid_rag_agent.eval
```

### Programmatic Usage

```python
from hybrid_rag_agent import HybridRetriever, MultiAgentOrchestrator
from hybrid_rag_agent.eval import build_benchmark_corpus

docs, _ = build_benchmark_corpus()
agent = MultiAgentOrchestrator(HybridRetriever(docs), top_k=3)

result = agent.run(
    "eliminate fragmented memory via block table paging",
    tool_call={
        "name": "kv_cache_memory_estimator",
        "params": {"layers": 32, "kv_heads": 8, "head_dim": 128, "seq_len": 4096, "batch_size": 8},
    },
)
print(result.verified, result.grounding_score, result.citations)
```

### Docker

```bash
docker build -t hybrid-rag-agent .
docker run --rm hybrid-rag-agent
```
