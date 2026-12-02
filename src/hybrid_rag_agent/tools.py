"""Standardized Tool-Calling Registry with schema validation, timeout circuit-breaking, and fallback."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Dict, Set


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


class ToolRegistry:
    """Controlled Tool-Calling bridge with parameter validation, timeout guard, and fallback."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_tools(self) -> Dict[str, str]:
        return {name: spec.description for name, spec in self._tools.items()}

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

        pool = ThreadPoolExecutor(max_workers=1)
        future = pool.submit(spec.handler, params)
        try:
            value = future.result(timeout=spec.timeout_s)
            return ToolResult(
                tool_name=name,
                ok=True,
                output=value,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except FuturesTimeout:
            future.cancel()
            if spec.fallback is not None:
                return ToolResult(
                    tool_name=name,
                    ok=True,
                    output=spec.fallback(params),
                    error=f"Timed out after {spec.timeout_s}s; fallback executed",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    fallback_used=True,
                )
            return ToolResult(
                tool_name=name,
                ok=False,
                error=f"Tool '{name}' timed out after {spec.timeout_s}s",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:  # noqa: BLE001
            if spec.fallback is not None:
                return ToolResult(
                    tool_name=name,
                    ok=True,
                    output=spec.fallback(params),
                    error=f"{type(exc).__name__}: {exc}; fallback executed",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    fallback_used=True,
                )
            return ToolResult(
                tool_name=name,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        finally:
            # Non-blocking shutdown so a hung tool never stalls the caller past timeout_s
            pool.shutdown(wait=False, cancel_futures=True)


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
