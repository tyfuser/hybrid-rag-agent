# hybrid-rag-agent

[![CI](https://github.com/tyfuser/hybrid-rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/tyfuser/hybrid-rag-agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](src/hybrid_rag_agent/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

A lightweight, production-oriented **Multi-Agent + Hybrid RAG + Tool-Calling & Evaluation Framework** built for verifiable, citation-grounded AI workflows:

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

## Ablation Benchmark

Reproduced via `PYTHONPATH=src python -m hybrid_rag_agent.eval`:

| Retrieval Mode | Recall@1 | Recall@3 | MRR@5 | NDCG@5 |
| :--- | ---: | ---: | ---: | ---: |
| `bm25` | 91.7% | 100.0% | 0.958 | 0.969 |
| `dense` | 100.0% | 100.0% | 1.000 | 1.000 |
| `hybrid` | 91.7% | 100.0% | 0.958 | 0.969 |
| `hybrid_rerank` | 91.7% | 100.0% | 0.958 | 0.969 |

*Note: `DenseIndex` accepts any production embedding model (`OpenAI`, `BGE-M3`, `E5`) via `embed_fn`; the default subword/character n-gram projector runs deterministically with zero external weights for fast CI verification.*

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
