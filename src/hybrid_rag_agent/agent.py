"""Four-stage Multi-Agent Closed-Loop Orchestrator with Citation Grounding Verifier."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Dict, Generator, List, Optional

from .retrieval import HybridRetriever, RetrievalHit
from .tools import ToolRegistry, ToolResult, build_default_registry


_CITATION_RE = re.compile(r"\[((?:doc-[a-zA-Z0-9_-]+)|(?:tool:[a-zA-Z0-9_-]+))\]")


@dataclass(frozen=True)
class CitationAudit:
    verified: bool
    grounding_score: float
    grounded_citations: List[str]
    unsupported_citations: List[str]


def audit_citations(
    text: str,
    valid_doc_ids: set[str],
    valid_tool_names: Optional[set[str]] = None,
) -> CitationAudit:
    """Audit all [doc-*] and [tool:*] citations against retrieved docs and executed tools.
    Benign prose brackets like [1] or [NOTE] are ignored; forged [tool:*] tags are caught.
    """
    valid_tools = valid_tool_names or set()
    found = _CITATION_RE.findall(text)
    grounded: List[str] = []
    unsupported: List[str] = []
    for c in found:
        if c.startswith("tool:"):
            tname = c[5:]
            if tname in valid_tools:
                grounded.append(c)
            else:
                unsupported.append(c)
        elif c in valid_doc_ids:
            grounded.append(c)
        else:
            unsupported.append(c)
    score = len(grounded) / len(found) if found else 0.0
    return CitationAudit(
        verified=bool(grounded) and not unsupported,
        grounding_score=score,
        grounded_citations=grounded,
        unsupported_citations=unsupported,
    )


def make_openai_synthesizer(
    base_url: str = "http://127.0.0.1:8080/v1/chat/completions",
    model: str = "paged-infer",
    api_key: str = "",
    timeout_s: float = 30.0,
) -> Callable[[str, List[RetrievalHit], List[ToolResult]], str]:
    """Create a real LLM synthesizer calling any OpenAI-compatible server (e.g. paged-infer or vLLM)."""
    import json
    from urllib.request import Request, urlopen

    def _synthesize(query: str, hits: List[RetrievalHit], tools: List[ToolResult]) -> str:
        ctx_lines = [f"[{h.doc.doc_id}] {h.doc.title}: {h.doc.content}" for h in hits]
        for tr in tools:
            if tr.ok:
                ctx_lines.append(f"[tool:{tr.tool_name}] {tr.output}")
        payload = {
            "model": model,
            "stream": False,
            "max_tokens": 128,
            "messages": [
                {
                    "role": "system",
                    "content": "Answer strictly using the provided sources and cite exact [doc-*] or [tool:*] IDs.",
                },
                {
                    "role": "user",
                    "content": f"Question: {query}\n\nSources:\n" + "\n".join(ctx_lines),
                },
            ],
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = Request(base_url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"])

    return _synthesize


@dataclass(frozen=True)
class AgentEvent:
    stage: str  # plan | retrieval | tool_call | verification | answer
    payload: Dict[str, Any]


@dataclass
class OrchestratorResult:
    query: str
    answer: str
    citations: List[str]
    grounding_score: float
    verified: bool
    hits: List[RetrievalHit] = field(default_factory=list)
    tool_results: List[ToolResult] = field(default_factory=list)
    events: List[AgentEvent] = field(default_factory=list)


class MultiAgentOrchestrator:
    """Closed-loop 4-stage pipeline:
    1. Planner: query analysis + tool routing
    2. Retriever: Hybrid BM25 + Dense + RRF + Rerank
    3. Executor: Tool Calling (with schema validation & timeout circuit-breaker)
    4. Verifier: Citation grounding audit to suppress unsupported claims
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        tools: Optional[ToolRegistry] = None,
        top_k: int = 3,
        synthesizer: Optional[Callable[[str, List[RetrievalHit], List[ToolResult]], str]] = None,
    ) -> None:
        self.retriever = retriever
        self.tools = tools or build_default_registry()
        self.top_k = top_k
        self.synthesizer = synthesizer

    def stream_run(
        self,
        query: str,
        tool_call: Optional[Dict[str, Any]] = None,
    ) -> Generator[AgentEvent, None, OrchestratorResult]:
        events: List[AgentEvent] = []

        # Stage 1: Planner
        plan_event = AgentEvent(
            stage="plan",
            payload={
                "query": query,
                "retrieval_mode": "hybrid_rerank",
                "requires_tool": tool_call is not None,
            },
        )
        events.append(plan_event)
        yield plan_event

        # Stage 2: Hybrid Retrieval
        hits = self.retriever.search(query, top_k=self.top_k, mode="hybrid_rerank")
        retrieval_event = AgentEvent(
            stage="retrieval",
            payload={
                "num_hits": len(hits),
                "doc_ids": [h.doc.doc_id for h in hits],
            },
        )
        events.append(retrieval_event)
        yield retrieval_event

        # Stage 3: Tool Execution (optional quantitative tool bridge)
        tool_results: List[ToolResult] = []
        if tool_call is not None:
            tr = self.tools.invoke(tool_call["name"], tool_call.get("params", {}))
            tool_results.append(tr)
            tool_event = AgentEvent(
                stage="tool_call",
                payload={
                    "tool": tr.tool_name,
                    "ok": tr.ok,
                    "output": tr.output,
                    "fallback_used": tr.fallback_used,
                    "latency_ms": round(tr.latency_ms, 3),
                },
            )
            events.append(tool_event)
            yield tool_event

        # Synthesize citation-grounded draft (or invoke plugged-in LLM synthesizer)
        if self.synthesizer is not None:
            draft_answer = self.synthesizer(query, hits, tool_results)
        else:
            lines: List[str] = []
            for h in hits:
                snippet = h.doc.content.strip().split(".")[0]
                lines.append(f"- {h.doc.title}: {snippet}. [{h.doc.doc_id}]")
            for tr in tool_results:
                if tr.ok:
                    lines.append(f"- Quantitative tool ({tr.tool_name}): {tr.output} [tool:{tr.tool_name}]")
            draft_answer = "\n".join(lines) if lines else "No grounded evidence found."

        # Stage 4: Verifier / Hallucination Guard (validates both [doc-*] and [tool:*])
        valid_ids = {h.doc.doc_id for h in hits}
        valid_tools = {tr.tool_name for tr in tool_results if tr.ok}
        audit = audit_citations(draft_answer, valid_ids, valid_tool_names=valid_tools)
        grounded_citations = audit.grounded_citations
        grounding_score = audit.grounding_score
        verified = bool(hits) and audit.verified

        verify_event = AgentEvent(
            stage="verification",
            payload={
                "verified": verified,
                "grounding_score": round(grounding_score, 3),
                "citations": grounded_citations,
                "unsupported_citations": audit.unsupported_citations,
            },
        )
        events.append(verify_event)
        yield verify_event

        answer_event = AgentEvent(stage="answer", payload={"text": draft_answer})
        events.append(answer_event)
        yield answer_event

        return OrchestratorResult(
            query=query,
            answer=draft_answer,
            citations=grounded_citations,
            grounding_score=grounding_score,
            verified=verified,
            hits=hits,
            tool_results=tool_results,
            events=events,
        )

    def run(
        self, query: str, tool_call: Optional[Dict[str, Any]] = None
    ) -> OrchestratorResult:
        gen = self.stream_run(query, tool_call=tool_call)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value
