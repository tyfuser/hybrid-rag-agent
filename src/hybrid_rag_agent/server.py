"""Zero-dependency HTTP/SSE Streaming Server for hybrid-rag-agent."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from typing import Any, Dict

from .agent import MultiAgentOrchestrator, make_openai_synthesizer
from .eval import build_benchmark_corpus
from .retrieval import HybridRetriever

_WEB_INDEX = Path(__file__).resolve().parents[2] / "web" / "index.html"


def create_agent_server(
    host: str = "127.0.0.1",
    port: int = 8081,
    orchestrator: MultiAgentOrchestrator | None = None,
) -> ThreadingHTTPServer:
    if orchestrator is None:
        docs, _ = build_benchmark_corpus()
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
        synthesizer = None
        if api_key or base_url:
            synthesizer = make_openai_synthesizer(
                base_url=base_url or "https://api.openai.com/v1/chat/completions",
                model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                api_key=api_key,
            )
        orchestrator = MultiAgentOrchestrator(
            HybridRetriever(docs),
            top_k=3,
            synthesizer=synthesizer,
        )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html") and _WEB_INDEX.exists():
                body = _WEB_INDEX.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "service": "hybrid-rag-agent",
                        "synthesizer_mode": orchestrator.synthesizer_mode,
                        "embedder_mode": orchestrator.retriever.embedder_mode,
                    },
                )
                return
            if self.path == "/v1/tools":
                self._send_json(200, {"tools": orchestrator.tools.list_tools()})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/agent/stream":
                self._send_json(404, {"error": "not_found"})
                return

            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError:
                self._send_json(400, {"error": "invalid_content_length"})
                return
            if length < 0 or length > 1_048_576:
                self._send_json(413, {"error": "payload_too_large"})
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
                if not isinstance(req, dict):
                    raise ValueError("JSON body must be an object")
            except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"invalid_json: {exc}"})
                return
            query = str(req.get("query", "")).strip()
            tool_call = req.get("tool_call")

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            for event in orchestrator.stream_run(query, tool_call=tool_call):
                frame = f"event: {event.stage}\ndata: {json.dumps(event.payload)}\n\n"
                self.wfile.write(frame.encode("utf-8"))
                self.wfile.flush()

            self.wfile.write(b"event: done\ndata: {}\n\n")
            self.wfile.flush()

    return ThreadingHTTPServer((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="hybrid-rag-agent HTTP/SSE server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8081, help="Bind port (default: 8081)")
    args = parser.parse_args()

    srv = create_agent_server(args.host, args.port)
    print(f"hybrid-rag-agent SSE server listening on http://{args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
