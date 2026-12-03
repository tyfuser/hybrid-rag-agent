"""Unit and integration tests for Hybrid RAG retrieval, Tool Calling circuit-breakers, and Multi-Agent verification."""
import threading
import time

from hybrid_rag_agent import (
    Document,
    HybridRetriever,
    MultiAgentOrchestrator,
    ToolRegistry,
    build_default_embedder,
    verify_answer,
)
from hybrid_rag_agent.eval import build_benchmark_corpus, run_ablation_benchmark
from hybrid_rag_agent.tools import ToolSpec, build_default_registry


def test_hybrid_retrieval_modes_and_ablation():
    results = {r.mode: r for r in run_ablation_benchmark()}
    assert set(results.keys()) == {"bm25", "dense", "hybrid", "hybrid_rerank"}
    assert results["hybrid_rerank"].recall_at_1 >= 0.85
    assert results["hybrid_rerank"].recall_at_3 == 1.0
    assert results["hybrid_rerank"].mrr_at_5 >= results["bm25"].mrr_at_5


def test_tool_registry_validation_timeout_and_fallback():
    reg = ToolRegistry()

    def slow_tool(_params):
        time.sleep(2.0)
        return "too-late"

    reg.register(
        ToolSpec(
            name="slow_lookup",
            description="Simulates a hung downstream RPC.",
            required_params={"id"},
            handler=slow_tool,
            timeout_s=0.05,
            fallback=lambda p: {"id": p["id"], "cached": True},
        )
    )

    # Missing param rejected immediately
    bad = reg.invoke("slow_lookup", {})
    assert not bad.ok
    assert "Missing required parameters" in bad.error

    # Timeout triggers non-blocking circuit-breaker fallback (must NOT wait 2.0s!)
    t0 = time.perf_counter()
    fb = reg.invoke("slow_lookup", {"id": "case-42"})
    elapsed = time.perf_counter() - t0
    assert fb.ok
    assert fb.fallback_used
    assert fb.output == {"id": "case-42", "cached": True}
    assert elapsed < 0.25, f"Circuit-breaker blocked caller for {elapsed:.2f}s"


def test_default_quantitative_tools():
    reg = build_default_registry()

    kv = reg.invoke(
        "kv_cache_memory_estimator",
        {"layers": 32, "kv_heads": 8, "head_dim": 128, "seq_len": 4096, "batch_size": 8},
    )
    assert kv.ok
    assert kv.output["kv_cache_gib"] == 4.0

    vol = reg.invoke(
        "lesion_volume_calculator",
        {"axis_a_mm": 12.0, "axis_b_mm": 10.0, "axis_c_mm": 8.0},
    )
    assert vol.ok
    assert vol.output["volume_mm3"] > 500.0


def test_multi_agent_closed_loop_streaming_and_citation_verification():
    docs, _ = build_benchmark_corpus()
    retriever = HybridRetriever(docs)
    agent = MultiAgentOrchestrator(retriever, top_k=3)

    events = []
    gen = agent.stream_run(
        "how does BlockTable prevent KV cache fragmentation",
        tool_call={
            "name": "kv_cache_memory_estimator",
            "params": {"layers": 32, "kv_heads": 8, "head_dim": 128, "seq_len": 2048},
        },
    )
    try:
        while True:
            events.append(next(gen))
    except StopIteration as stop:
        result = stop.value

    stages = [e.stage for e in events]
    assert stages == ["plan", "retrieval", "tool_call", "verification", "answer"]
    assert result.verified
    assert result.grounding_score == 1.0
    assert "doc-paged-attn" in result.citations
    assert len(result.tool_results) == 1 and result.tool_results[0].ok


def test_default_embedder_reports_offline_hash_fallback(monkeypatch):
    monkeypatch.delenv("HYBRID_RAG_BGE_DIR", raising=False)
    embed_fn, mode = build_default_embedder()
    assert mode == "offline-hash-fallback"
    vec = embed_fn("BlockTable paging")
    assert len(vec) == 256

    docs, _ = build_benchmark_corpus()
    retriever = HybridRetriever(docs)
    assert retriever.embedder_mode == "offline-hash-fallback"


def test_hung_thread_does_not_leak_semaphore_permit_until_worker_finishes():
    # High failure_threshold keeps circuit CLOSED so we isolate per-tool semaphore accounting
    reg = ToolRegistry(max_workers=4, failure_threshold=10)
    release_worker = threading.Event()
    worker_started = threading.Event()

    def hung_tool(params):
        worker_started.set()
        if params.get("block"):
            release_worker.wait(timeout=2.0)
        return {"ok": True}

    reg.register(
        ToolSpec(
            name="hung_rpc",
            description="Blocks worker thread past timeout.",
            required_params={"block"},
            handler=hung_tool,
            timeout_s=0.05,
            fallback=lambda _p: {"fallback": True},
            max_concurrency=1,
        )
    )

    # First call times out, but the worker thread is STILL running and must retain its permit
    r1 = reg.invoke("hung_rpc", {"block": True})
    assert r1.ok and r1.fallback_used
    assert "timed out" in r1.error
    assert worker_started.wait(timeout=1.0)

    # Second call while worker is still hung must hit per-tool concurrency limit immediately
    r2 = reg.invoke("hung_rpc", {"block": False})
    assert r2.ok and r2.fallback_used
    assert "Per-tool concurrency limit reached" in r2.error

    # Once the hung worker finishes, done_callback releases the permit and next call succeeds
    release_worker.set()
    deadline = time.monotonic() + 1.0
    r3 = None
    while time.monotonic() < deadline:
        r3 = reg.invoke("hung_rpc", {"block": False})
        if r3.ok and not r3.fallback_used:
            break
        time.sleep(0.01)
    assert r3 is not None and r3.ok and not r3.fallback_used
    assert r3.output == {"ok": True}


def test_orchestrator_catches_hallucinating_synthesizer():
    docs, _ = build_benchmark_corpus()
    retriever = HybridRetriever(docs)

    def hallucinating_llm(_q, hits, _tools):
        return (
            f"{hits[0].doc.title} [{hits[0].doc.doc_id}] "
            "plus fabricated claim [doc-nonexistent-999]."
        )

    agent = MultiAgentOrchestrator(retriever, top_k=3, synthesizer=hallucinating_llm)
    res = agent.run("eliminate fragmented memory via block table paging")
    assert not res.verified
    assert res.grounding_score == 0.5
    stages = [e.stage for e in res.events]
    assert "answer" not in stages
    assert "verification_failed" in stages
    verify_evt = [e for e in res.events if e.stage == "verification"][0]
    assert verify_evt.payload["unsupported_citations"] == ["doc-nonexistent-999"]


def test_verifier_catches_fabricated_claim_with_real_doc_id():
    docs, _ = build_benchmark_corpus()
    retriever = HybridRetriever(docs)

    def fabricated_with_real_id(_q, hits, _tools):
        return f"Quantum teleportation increases GPU clock speed by 500% [{hits[0].doc.doc_id}]."

    agent = MultiAgentOrchestrator(retriever, top_k=3, synthesizer=fabricated_with_real_id)
    res = agent.run("eliminate fragmented memory via block table paging")
    assert not res.verified
    assert res.grounding_score == 0.0
    stages = [e.stage for e in res.events]
    assert "answer" not in stages
    assert "verification_failed" in stages

    audit = verify_answer(
        f"Quantum teleportation increases GPU clock speed by 500% [{res.hits[0].doc.doc_id}].",
        res.hits,
    )
    assert not audit.verified
    assert len(audit.ungrounded_claims) == 1


def test_bge_retriever_defaults_and_batch_encoding():
    class FakeBGEEmbedder:
        embedder_mode = "bge-small-en-v1.5"

        def __init__(self):
            self.batch_calls = 0
            self.single_calls = 0

        def encode_batch(self, texts):
            self.batch_calls += 1
            return [[1.0, 0.0] for _ in texts]

        def __call__(self, text):
            self.single_calls += 1
            return [1.0, 0.0]

    docs, _ = build_benchmark_corpus()
    embedder = FakeBGEEmbedder()
    retriever = HybridRetriever(docs, embed_fn=embedder)
    assert retriever.embedder_mode == "bge-small-en-v1.5"
    assert retriever.bm25_weight == 0.45
    assert retriever.dense_weight == 0.55
    assert embedder.batch_calls == 1
    assert embedder.single_calls == 0


def test_stage1_planner_tool_schema_and_routing():
    docs, _ = build_benchmark_corpus()
    retriever = HybridRetriever(docs)
    reg = build_default_registry()
    schemas = reg.to_openai_tools()
    names = {s["function"]["name"] for s in schemas}
    assert {"kv_cache_memory_estimator", "lesion_volume_calculator"} <= names

    def mock_planner(_query, _tools):
        return {
            "name": "kv_cache_memory_estimator",
            "arguments": {"layers": 32, "kv_heads": 8, "head_dim": 128, "seq_len": 2048},
        }

    mock_planner.mode = "openai_tools"
    agent = MultiAgentOrchestrator(retriever, tools=reg, top_k=3, planner=mock_planner)
    res = agent.run("estimate KV cache memory for BlockTable paging")
    assert res.verified
    assert len(res.tool_results) == 1 and res.tool_results[0].ok
    plan_evt = [e for e in res.events if e.stage == "plan"][0]
    assert plan_evt.payload["requires_tool"] is True
    assert plan_evt.payload["planner_mode"] == "openai_tools"
