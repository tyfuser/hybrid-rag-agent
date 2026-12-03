"""Four-stage Multi-Agent Closed-Loop Orchestrator with Citation Grounding Verifier."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Dict, Generator, List, Optional, Sequence

from .retrieval import HybridRetriever, RetrievalHit, tokenize
from .tools import ToolRegistry, ToolResult, build_default_registry


_CITATION_RE = re.compile(r"\[((?:doc-[a-zA-Z0-9_-]+)|(?:tool:[a-zA-Z0-9_-]+))\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?!\[(?:doc-|tool:))")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "did", "do", "does", "for", "from", "had", "has", "have", "in",
        "into", "is", "it", "its", "no", "not", "of", "on", "or", "plus", "that",
        "the", "their", "these", "this", "those", "to", "use", "used", "uses",
        "using", "via", "was", "were", "will", "with", "quantitative", "tool",
    }
)


def _content_tokens(text: str) -> List[str]:
    clean = _CITATION_RE.sub(" ", text)
    return [
        tok
        for tok in tokenize(clean)
        if tok not in _STOPWORDS and (len(tok) >= 3 or any(ch.isdigit() for ch in tok))
    ]


@dataclass(frozen=True)
class CitationAudit:
    verified: bool
    grounding_score: float
    grounded_citations: List[str]
    unsupported_citations: List[str]
    ungrounded_claims: List[str] = field(default_factory=list)


def audit_citations(
    text: str,
    valid_doc_ids: set[str],
    valid_tool_names: Optional[set[str]] = None,
    doc_texts: Optional[Dict[str, str]] = None,
    tool_texts: Optional[Dict[str, str]] = None,
    min_lexical_overlap: float = 0.25,
) -> CitationAudit:
    """Audit all [doc-*] and [tool:*] citations against retrieved docs and executed tools.

    Verifies:
    (a) Every cited [doc-*] / [tool:*] ID exists in retrieved evidence / executed tools.
    (b) When source texts (`doc_texts` / `tool_texts`) are provided, verifies lexical content
        grounding between each cited claim and its referenced source above `min_lexical_overlap`.
    Benign prose brackets like [1] or [NOTE] are ignored.
    """
    valid_tools = valid_tool_names or set()
    check_lexical = doc_texts is not None or tool_texts is not None
    doc_token_sets: Dict[str, set[str]] = (
        {did: set(tokenize(body)) for did, body in (doc_texts or {}).items()} if check_lexical else {}
    )
    tool_token_sets: Dict[str, set[str]] = (
        {tname: set(tokenize(body)) for tname, body in (tool_texts or {}).items()} if check_lexical else {}
    )

    grounded: List[str] = []
    unsupported: List[str] = []
    ungrounded_claims: List[str] = []
    total_found = 0

    segments: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        segments.extend(seg.strip() for seg in _SENTENCE_SPLIT_RE.split(line) if seg.strip())

    for seg in segments:
        matches = list(_CITATION_RE.finditer(seg))
        if not matches:
            continue
        prev_end = 0
        for m in matches:
            total_found += 1
            cite = m.group(1)
            claim_slice = seg[prev_end : m.start()].strip()
            prev_end = m.end()

            if cite.startswith("tool:"):
                tname = cite[5:]
                id_valid = tname in valid_tools
                src_tokens = tool_token_sets.get(tname) if check_lexical else None
            else:
                id_valid = cite in valid_doc_ids
                src_tokens = doc_token_sets.get(cite) if check_lexical else None

            if not id_valid:
                unsupported.append(cite)
                continue

            if check_lexical and src_tokens is not None:
                c_tokens = _content_tokens(claim_slice) or _content_tokens(seg)
                if not c_tokens:
                    overlap = 0.0
                else:
                    overlap = sum(1 for tok in c_tokens if tok in src_tokens) / len(c_tokens)
                if overlap < min_lexical_overlap:
                    ungrounded_claims.append(claim_slice or seg)
                    continue

            grounded.append(cite)

    score = len(grounded) / total_found if total_found else 0.0
    verified = bool(grounded) and not unsupported and not ungrounded_claims
    return CitationAudit(
        verified=verified,
        grounding_score=score,
        grounded_citations=grounded,
        unsupported_citations=unsupported,
        ungrounded_claims=ungrounded_claims,
    )


def verify_answer(
    text: str,
    hits: Sequence[RetrievalHit],
    tool_results: Sequence[ToolResult] = (),
    min_lexical_overlap: float = 0.25,
) -> CitationAudit:
    """Verify an answer for both citation ID existence and lexical content grounding."""
    doc_texts = {h.doc.doc_id: h.doc.full_text for h in hits}
    tool_texts = {tr.tool_name: f"{tr.tool_name} {tr.output}" for tr in tool_results if tr.ok}
    return audit_citations(
        text,
        valid_doc_ids=set(doc_texts.keys()),
        valid_tool_names=set(tool_texts.keys()),
        doc_texts=doc_texts,
        tool_texts=tool_texts,
        min_lexical_overlap=min_lexical_overlap,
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

    _synthesize.mode = "openai"  # type: ignore[attr-defined]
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
        min_lexical_overlap: float = 0.25,
    ) -> None:
        self.retriever = retriever
        self.tools = tools or build_default_registry()
        self.top_k = top_k
        self.synthesizer = synthesizer
        self.min_lexical_overlap = min_lexical_overlap

    @property
    def synthesizer_mode(self) -> str:
        if self.synthesizer is None:
            return "deterministic_extractive"
        return str(getattr(self.synthesizer, "mode", "openai"))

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

        # Stage 4: Verifier / Hallucination Guard (citation ID existence + lexical content grounding)
        audit = verify_answer(
            draft_answer,
            hits,
            tool_results=tool_results,
            min_lexical_overlap=self.min_lexical_overlap,
        )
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
                "ungrounded_claims": audit.ungrounded_claims,
            },
        )
        events.append(verify_event)
        yield verify_event

        if verified:
            final_answer = draft_answer
            answer_event = AgentEvent(stage="answer", payload={"text": final_answer, "verified": True})
            events.append(answer_event)
            yield answer_event
        else:
            final_answer = (
                "Verification failed: refusing to emit an unverified answer. "
                f"Unsupported citations: {audit.unsupported_citations}; "
                f"ungrounded claims: {len(audit.ungrounded_claims)}."
            )
            fail_event = AgentEvent(
                stage="verification_failed",
                payload={
                    "verified": False,
                    "reason": final_answer,
                    "unsupported_citations": audit.unsupported_citations,
                    "ungrounded_claims": audit.ungrounded_claims,
                },
            )
            events.append(fail_event)
            yield fail_event

        return OrchestratorResult(
            query=query,
            answer=final_answer,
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
