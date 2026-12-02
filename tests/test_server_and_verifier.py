"""End-to-end SSE server tests and hallucination citation audit tests."""
import json
import threading
from urllib.request import Request, urlopen

from hybrid_rag_agent.agent import audit_citations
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
