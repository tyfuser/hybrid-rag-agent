"""End-to-end SSE server tests and hallucination citation audit tests."""
import json
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from hybrid_rag_agent.agent import (
    MultiAgentOrchestrator,
    audit_citations,
    make_openai_planner,
    make_openai_synthesizer,
    verify_answer,
)
from hybrid_rag_agent.eval import build_benchmark_corpus
from hybrid_rag_agent.retrieval import Document, HybridRetriever, RetrievalHit
from hybrid_rag_agent.server import create_agent_server


def test_citation_audit_catches_hallucinated_references():
    valid = {"doc-paged-attn", "doc-moe-routing"}
    hallucinated_answer = (
        "PagedAttention uses BlockTable [doc-paged-attn] and imaginary study [doc-hallucinated-99]."
    )
    audit = audit_citations(hallucinated_answer, valid)
    assert not audit.verified
    assert audit.grounding_score == 0.5
    assert audit.grounded_citations == ["doc-paged-attn"]
    assert audit.unsupported_citations == ["doc-hallucinated-99"]


def test_agent_sse_streaming_endpoint_and_tools_listing():
    server = create_agent_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "hybrid-rag-agent" in html and "Run 4-Stage Agent" in html
            assert "DETERMINISTIC EXTRACTIVE MODE" in html
            assert "OPENAI LLM MODE" in html

        with urlopen(f"http://127.0.0.1:{port}/health") as resp:
            assert resp.status == 200
            health = json.loads(resp.read())
            assert health["status"] == "ok"
            assert health["synthesizer_mode"] == "deterministic_extractive"
            assert health["embedder_mode"] == "offline-hash-fallback"

        with urlopen(f"http://127.0.0.1:{port}/v1/tools") as resp:
            assert resp.status == 200
            tools = json.loads(resp.read())["tools"]
            assert "kv_cache_memory_estimator" in tools
            assert "lesion_volume_calculator" in tools

        body = json.dumps(
            {
                "query": "migrating cuda warp 32 shuffles to wavefront 64",
                "tool_call": {
                    "name": "lesion_volume_calculator",
                    "params": {"axis_a_mm": 10.0, "axis_b_mm": 10.0, "axis_c_mm": 10.0},
                },
            }
        ).encode("utf-8")
        req = Request(
            f"http://127.0.0.1:{port}/v1/agent/stream",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            assert resp.status == 200
            sse = resp.read().decode("utf-8")
            for stage in ("plan", "retrieval", "tool_call", "verification", "answer", "done"):
                assert f"event: {stage}" in sse
            assert "doc-wavefront64" in sse
    finally:
        server.shutdown()
        server.server_close()


def test_agent_sse_emits_verification_failed_and_no_answer_when_unverified():
    docs, _ = build_benchmark_corpus()
    orch = MultiAgentOrchestrator(
        HybridRetriever(docs),
        top_k=3,
        synthesizer=lambda _q, hits, _t: f"Completely fabricated bananas on Mars [{hits[0].doc.doc_id}].",
    )
    server = create_agent_server("127.0.0.1", 0, orchestrator=orch)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        body = json.dumps({"query": "eliminate fragmented memory via block table paging"}).encode("utf-8")
        req = Request(
            f"http://127.0.0.1:{port}/v1/agent/stream",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as resp:
            assert resp.status == 200
            sse = resp.read().decode("utf-8")
            assert "event: verification_failed" in sse
            assert "event: answer" not in sse
            assert "event: done" in sse
    finally:
        server.shutdown()
        server.server_close()


def test_verifier_rejects_uncited_declarative_sentence():
    docs, _ = build_benchmark_corpus()
    hit = RetrievalHit(doc=docs[0], score=1.0, source="rerank")
    text = (
        f"PagedAttention partitions KV cache into fixed-size physical blocks [{docs[0].doc_id}]. "
        "This extra declarative sentence makes an unsupported claim without any citation."
    )
    audit = verify_answer(text, [hit])
    assert not audit.verified
    assert len(audit.uncited_claims) == 1
    assert "without any citation" in audit.uncited_claims[0]
    assert audit.grounding_score == 0.5


def test_verifier_rejects_negation_and_polarity_flips():
    pos_doc = Document(
        "doc-pos",
        "PagedAttention Fragmentation",
        "PagedAttention eliminates external fragmentation and enables prefix sharing.",
    )
    pos_hit = RetrievalHit(doc=pos_doc, score=1.0, source="rerank")
    flipped_to_neg = "PagedAttention does not eliminate external fragmentation [doc-pos]."
    audit_neg = verify_answer(flipped_to_neg, [pos_hit])
    assert not audit_neg.verified
    assert len(audit_neg.polarity_conflicts) == 1
    assert audit_neg.grounded_citations == []

    neg_doc = Document(
        "doc-neg",
        "Legacy Allocator",
        "Legacy contiguous allocation cannot eliminate external fragmentation under variable lengths.",
    )
    neg_hit = RetrievalHit(doc=neg_doc, score=1.0, source="rerank")
    flipped_to_pos = "Legacy contiguous allocation eliminates external fragmentation under variable lengths [doc-neg]."
    audit_pos = verify_answer(flipped_to_pos, [neg_hit])
    assert not audit_pos.verified
    assert len(audit_pos.polarity_conflicts) == 1


def test_openai_factories_reject_non_http_url_schemes():
    with pytest.raises(ValueError, match="http:// and https://"):
        make_openai_synthesizer(base_url="file:///etc/passwd")
    with pytest.raises(ValueError, match="http:// and https://"):
        make_openai_synthesizer(base_url="ftp://example.com/v1/chat/completions")
    with pytest.raises(ValueError, match="http:// and https://"):
        make_openai_planner(base_url="file:///etc/hosts")

    # Valid http/https URLs succeed
    synth = make_openai_synthesizer(base_url="https://api.openai.com/v1/chat/completions")
    assert getattr(synth, "mode", None) == "openai"


def test_server_returns_400_before_sse_on_malformed_payloads():
    server = create_agent_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        invalid_payloads = [
            {"query": "valid query", "tool_call": "not-a-dict"},
            {"query": "valid query", "tool_call": {"name": 123, "arguments": {}}},
            {"query": "valid query", "tool_call": {"name": "kv_cache_memory_estimator", "arguments": "bad"}},
            {"query": "valid query", "tool_call": {"name": "kv_cache_memory_estimator"}},
            {"query": "   "},
            {"query": "valid query", "top_k": 0},
            {"query": "valid query", "top_k": True},
        ]
        for payload in invalid_payloads:
            req = Request(
                f"http://127.0.0.1:{port}/v1/agent/stream",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(HTTPError) as exc_info:
                urlopen(req)
            err = exc_info.value
            assert err.code == 400
            assert "application/json" in err.headers.get("Content-Type", "")
            body = json.loads(err.read().decode("utf-8"))
            assert "error" in body
    finally:
        server.shutdown()
        server.server_close()
