"""Standardized Tool-Calling Registry with schema validation, timeout circuit-breaking, and fallback."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from dataclasses import dataclass
import math
import threading
import time
from typing import Any, Callable, Dict, List, Set


@dataclass(frozen=True)
class ToolResult:
    tool_name: str
    ok: bool
    output: Any = None
    error: str = ""
    latency_ms: float = 0.0
    fallback_used: bool = False


@dataclass
class ToolSpec:
    name: str
    description: str
    required_params: Set[str]
    handler: Callable[[Dict[str, Any]], Any]
    timeout_s: float = 2.0
    fallback: Callable[[Dict[str, Any]], Any] | None = None
    max_concurrency: int = 2


class ToolRegistry:
    """Controlled Tool-Calling bridge with parameter validation, bounded worker pool,
    stateful circuit-breaker (CLOSED -> OPEN -> HALF_OPEN), and protected fallback.
    """

    def __init__(
        self,
        max_workers: int = 8,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 5.0,
    ) -> None:
        self._tools: Dict[str, ToolSpec] = {}
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="tool-exec")
        self._lock = threading.Lock()
        self._failure_threshold = failure_threshold
        self._recovery_timeout_s = recovery_timeout_s
        self._failures: Dict[str, int] = {}
        self._open_until: Dict[str, float] = {}
        self._half_open_probe: Dict[str, bool] = {}
        self._tool_semaphores: Dict[str, threading.Semaphore] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec
        self._tool_semaphores[spec.name] = threading.Semaphore(max(1, spec.max_concurrency))

    def list_tools(self) -> Dict[str, str]:
        return {name: spec.description for name, spec in self._tools.items()}

    def to_openai_tools(self) -> List[Dict[str, Any]]:
        """Export registered tools as OpenAI Chat Completions `tools` function-calling schemas."""
        schemas: List[Dict[str, Any]] = []
        for spec in self._tools.values():
            props = {
                param: {"type": "number", "description": f"Parameter '{param}' for {spec.name}."}
                for param in sorted(spec.required_params)
            }
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": {
                            "type": "object",
                            "properties": props,
                            "required": sorted(spec.required_params),
                        },
                    },
                }
            )
        return schemas

    def circuit_state(self, name: str) -> str:
        with self._lock:
            until = self._open_until.get(name, 0.0)
            if until <= 0.0:
                return "CLOSED"
            return "OPEN" if time.monotonic() < until else "HALF_OPEN"

    def _run_fallback(self, spec: ToolSpec, params: Dict[str, Any], reason: str, t0: float) -> ToolResult:
        if spec.fallback is None:
            return ToolResult(
                tool_name=spec.name,
                ok=False,
                error=reason,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        try:
            out = spec.fallback(params)
            return ToolResult(
                tool_name=spec.name,
                ok=True,
                output=out,
                error=f"{reason}; fallback executed",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                fallback_used=True,
            )
        except Exception as fb_exc:  # noqa: BLE001
            return ToolResult(
                tool_name=spec.name,
                ok=False,
                error=f"{reason}; fallback failed: {type(fb_exc).__name__}: {fb_exc}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

    def _record_failure(self, name: str) -> None:
        with self._lock:
            count = self._failures.get(name, 0) + 1
            self._failures[name] = count
            if count >= self._failure_threshold:
                self._open_until[name] = time.monotonic() + self._recovery_timeout_s

    def _record_success(self, name: str) -> None:
        with self._lock:
            self._failures[name] = 0
            self._open_until.pop(name, None)

    def invoke(self, name: str, params: Dict[str, Any]) -> ToolResult:
        t0 = time.perf_counter()
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(
                tool_name=name,
                ok=False,
                error=f"Unknown tool: {name}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        missing = [p for p in spec.required_params if p not in params]
        if missing:
            return ToolResult(
                tool_name=name,
                ok=False,
                error=f"Missing required parameters: {', '.join(sorted(missing))}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        state = self.circuit_state(name)
        if state == "OPEN":
            return self._run_fallback(spec, params, f"Circuit OPEN for tool '{name}'", t0)
        if state == "HALF_OPEN":
            with self._lock:
                if self._half_open_probe.get(name, False):
                    return self._run_fallback(spec, params, f"Circuit HALF_OPEN probe in flight for '{name}'", t0)
                self._half_open_probe[name] = True

        sem = self._tool_semaphores.get(name)
        if sem is not None and not sem.acquire(blocking=False):
            return self._run_fallback(spec, params, f"Per-tool concurrency limit reached for '{name}'", t0)

        permit_lock = threading.Lock()
        permit_released = False

        def _release_permit(_fut: Any = None) -> None:
            nonlocal permit_released
            if sem is None:
                return
            with permit_lock:
                if permit_released:
                    return
                permit_released = True
            sem.release()

        try:
            future = self._pool.submit(spec.handler, params)
        except Exception as exc:  # noqa: BLE001
            _release_permit()
            with self._lock:
                self._half_open_probe.pop(name, None)
            self._record_failure(name)
            return self._run_fallback(spec, params, f"{type(exc).__name__}: {exc}", t0)

        # Release the per-tool semaphore ONLY when the worker thread actually finishes
        # (prevents hung timed-out threads from leaking permits and over-subscribing the pool).
        future.add_done_callback(_release_permit)

        try:
            value = future.result(timeout=spec.timeout_s)
            self._record_success(name)
            return ToolResult(
                tool_name=name,
                ok=True,
                output=value,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except FuturesTimeout:
            future.cancel()
            self._record_failure(name)
            return self._run_fallback(spec, params, f"Tool '{name}' timed out after {spec.timeout_s}s", t0)
        except Exception as exc:  # noqa: BLE001
            self._record_failure(name)
            return self._run_fallback(spec, params, f"{type(exc).__name__}: {exc}", t0)
        finally:
            with self._lock:
                self._half_open_probe.pop(name, None)
            # If the future already finished (normal completion, exception, or cancelled before start),
            # release synchronously to avoid any microsecond callback race for sequential callers.
            # If still running (hung worker after timeout), leave release to the done_callback.
            if future.done():
                _release_permit()


def build_default_registry() -> ToolRegistry:
    """Register domain quantitative tools (KV-cache sizing & ellipsoidal lesion volume)."""
    reg = ToolRegistry()

    def kv_cache_gb(params: Dict[str, Any]) -> Dict[str, float]:
        # 2 (K+V) * layers * kv_heads * head_dim * seq_len * batch * dtype_bytes
        layers = int(params["layers"])
        kv_heads = int(params["kv_heads"])
        head_dim = int(params["head_dim"])
        seq_len = int(params["seq_len"])
        batch = int(params.get("batch_size", 1))
        dtype_bytes = int(params.get("dtype_bytes", 2))
        total_bytes = 2 * layers * kv_heads * head_dim * seq_len * batch * dtype_bytes
        return {"kv_cache_gib": round(total_bytes / (1024**3), 4)}

    def lesion_volume_mm3(params: Dict[str, Any]) -> Dict[str, float]:
        # Standard clinical ellipsoid volume approximation: (pi / 6) * a * b * c
        a = float(params["axis_a_mm"])
        b = float(params["axis_b_mm"])
        c = float(params["axis_c_mm"])
        vol = (math.pi / 6.0) * a * b * c
        return {"volume_mm3": round(vol, 2), "volume_ml": round(vol / 1000.0, 4)}

    reg.register(
        ToolSpec(
            name="kv_cache_memory_estimator",
            description="Calculate exact KV-cache memory footprint in GiB for GQA/MHA LLMs.",
            required_params={"layers", "kv_heads", "head_dim", "seq_len"},
            handler=kv_cache_gb,
        )
    )
    reg.register(
        ToolSpec(
            name="lesion_volume_calculator",
            description="Compute quantitative 3D ellipsoid lesion volume from orthogonal axes (mm).",
            required_params={"axis_a_mm", "axis_b_mm", "axis_c_mm"},
            handler=lesion_volume_mm3,
        )
    )
    return reg
