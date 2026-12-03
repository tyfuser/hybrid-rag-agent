<div align="center">

# hybrid-rag-agent

**An end-to-end, citation-verified Multi-Agent + Hybrid RAG framework — with a built-in Live Web Console and real BEIR SciFact benchmarks.**

[![CI](https://github.com/tyfuser/hybrid-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/tyfuser/hybrid-rag-agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](src/hybrid_rag_agent/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

[Overview](#overview) · [Architecture](#architecture) · [BEIR SciFact Benchmark](#real-world-benchmark-beir-scifact-5183-scientific-abstracts--300-test-queries) · [Quick Start](#quick-start)

</div>

<p align="center">
  <img src="docs/scifact_ablation.png" width="88%" alt="BEIR SciFact 5,183 biomedical abstracts retrieval ablation across BM25, BGE-small, Weighted RRF, and IDF Rerank" />
</p>

---

## Overview

`hybrid-rag-agent` combines lexical + neural retrieval, stateful tool-calling circuit-breakers, and strict citation auditing into a clean end-to-end Python stack:

- **Hybrid Retrieval (`retrieval.py`):** Fuses from-scratch **Okapi BM25** with **`PureTorchBGE`** (`BAAI/bge-small-en-v1.5`, pure PyTorch + safetensors, lazy-imported) via **Weighted RRF + IDF Reranking**, with an explicit `HashEmbedder` (`offline-hash-fallback`) for zero-dependency CI.
- **Stateful Tool Circuit-Breaker (`tools.py`):** Bounded worker pool with schema validation, non-blocking wall-clock timeouts, hung-thread-safe per-tool semaphore permits (released only on worker completion), protected fallbacks, and `CLOSED → OPEN → HALF_OPEN` state transitions.
- **Pluggable LLM & Dual Citation + Lexical Grounding Verifier (`agent.py`, `server.py`):** Plugs into `paged-infer` / vLLM / OpenAI via `make_openai_synthesizer()`, verifies both `[doc-*]` / `[tool:*]` ID existence AND lexical content grounding (`verify_answer()`), suppresses unverified answers (`event: verification_failed`), and streams all 4 stages live to `http://127.0.0.1:8081`.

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
- On BEIR SciFact (300 queries), standalone dense **`BAAI/bge-small-en-v1.5`** achieves the highest `NDCG@10` (**`0.7022`**) and `Recall@1` (`60.0%`), while **`hybrid`** (BM25 + BGE-small Weighted RRF) improves **`Recall@5`** (`78.7%` vs `76.7%` dense / `72.0%` BM25) and **`hybrid_rerank`** improves **`Recall@10`** (`83.7%` vs `83.0%` dense / `78.3%` BM25) at `0.6980` `NDCG@10` — valuable for downstream LLM readers where missing evidence in Top-10 caps answer faithfulness.

### 2. Zero-Weight Fallback Ablation (Why Naive 1:1 RRF Fails)
Reproduced via [`scripts/eval_beir_scifact.py`](scripts/eval_beir_scifact.py) (zero external weights):
- Unweighted 1:1 RRF regresses `NDCG@10` from `0.6434` to `0.5535` when fusing a weak zero-weight dense retriever (`0.3623`) with BM25; switching to **Weighted RRF (`0.8 / 0.2`) + IDF Rerank** recovers `+6.75` NDCG@10 (`0.6255`) and beats pure BM25 on `Recall@5` (`73.0%` vs `72.0%`).

---

## Quick Start

```bash
# Run unit & integration tests (uses zero-dependency offline-hash-fallback)
PYTHONPATH=src pytest -v

# Run the retrieval ablation benchmark
PYTHONPATH=src python -m hybrid_rag_agent.eval

# Launch the live 4-stage HTTP/SSE web console on http://127.0.0.1:8081
# (defaults to DETERMINISTIC EXTRACTIVE MODE; bind host overridable via --host)
PYTHONPATH=src python -m hybrid_rag_agent.server --port 8081

# Optional: enable OpenAI / vLLM / paged-infer LLM synthesis (OPENAI LLM MODE)
OPENAI_API_KEY="sk-..." PYTHONPATH=src python -m hybrid_rag_agent.server --port 8081

# Optional: enable local BAAI/bge-small-en-v1.5 neural dense embeddings (requires `pip install -e ".[neural]"`)
HYBRID_RAG_BGE_DIR=/path/to/bge-small-en-v1.5 PYTHONPATH=src python -m hybrid_rag_agent.server --port 8081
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
docker run --rm -p 8081:8081 hybrid-rag-agent
```
