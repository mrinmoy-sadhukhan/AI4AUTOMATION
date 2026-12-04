"""Tiny opt-in helpers for instrumenting existing Planner/ST/Rust generators.

Import these inside predict_two_adapter.py and predict_rust_adapter.py.
Do not replace existing generation, validation, or repair logic.

Example:
    trace = AttemptTrace()
    with Stopwatch() as generation:
        code0 = existing_generate(...)
    with Stopwatch() as validation:
        passed0, errors0 = existing_validate(code0, ...)
    trace.add("initial", code0, passed0, errors0,
              generation.seconds, validation.seconds)
    # Repeat for actual repair attempts with kind="repair".
    detailed_row["analysis_trace"] = {"st": trace.to_dict()}

Use a separate planner and ST trace when both occur in the same script:
    detailed_row["analysis_trace"] = {
        "planner": plan_trace.to_dict(), "st": st_trace.to_dict()
    }
"""
from __future__ import annotations
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any


class Stopwatch:
    def __init__(self) -> None:
        self.seconds: float | None = None
        self._start: float | None = None

    def __enter__(self) -> "Stopwatch":
        self._start = perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._start is not None:
            self.seconds = round(perf_counter() - self._start, 6)


@dataclass
class AttemptTrace:
    attempts: list[dict[str, Any]] = field(default_factory=list)

    def add(
        self, kind: str, code: str, valid: bool | None,
        errors: list[Any] | None = None,
        generation_seconds: float | None = None,
        validation_seconds: float | None = None,
    ) -> None:
        if kind not in ("initial", "repair"):
            raise ValueError("attempt kind must be 'initial' or 'repair'")
        self.attempts.append({
            "kind": kind,
            "code": code,
            "valid": valid,
            "errors": errors if errors is not None else [],
            "generation_seconds": generation_seconds,
            "validation_seconds": validation_seconds,
        })

    def to_dict(self) -> dict[str, Any]:
        return {"attempts": self.attempts}


# CUDA allocator statistics are process-scoped PyTorch measurements, unlike
# device-wide nvidia-smi used by the parent runner. Missing CUDA => no estimate.
def cuda_memory_snapshot() -> dict[str, Any] | None:
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        device = torch.cuda.current_device()
        torch.cuda.synchronize(device)
        properties = torch.cuda.get_device_properties(device)
        mib = 1024.0 ** 2
        return {
            "gpu_index": int(device),
            "gpu_device_name": str(properties.name),
            "gpu_total_memory_mib": round(int(properties.total_memory) / mib, 4),
            "cuda_memory_allocated_mib": round(torch.cuda.memory_allocated(device) / mib, 4),
            "cuda_memory_reserved_mib": round(torch.cuda.memory_reserved(device) / mib, 4),
        }
    except (ImportError, RuntimeError, AssertionError, AttributeError):
        return None


def start_cuda_memory_probe() -> dict[str, Any] | None:
    """Reset CUDA peak counters just before a generation attempt.

    The peak includes persistent model memory; the 'above_start' field is
    *not* the size of the model or of allocations cumulatively performed.
    """
    before = cuda_memory_snapshot()
    if before is None:
        return None
    try:
        import torch
        torch.cuda.reset_peak_memory_stats(before["gpu_index"])
        return before
    except (RuntimeError, AssertionError, AttributeError):
        return None


def finish_cuda_memory_probe(before: dict[str, Any] | None) -> dict[str, Any]:
    if before is None:
        return {}
    try:
        import torch
        device = before["gpu_index"]
        torch.cuda.synchronize(device)
        mib = 1024.0 ** 2
        peak_allocated = torch.cuda.max_memory_allocated(device) / mib
        peak_reserved = torch.cuda.max_memory_reserved(device) / mib
        result = dict(cuda_memory_snapshot() or {})
        result.update({
            "cuda_baseline_allocated_mib": before["cuda_memory_allocated_mib"],
            "cuda_baseline_reserved_mib": before["cuda_memory_reserved_mib"],
            "cuda_peak_allocated_mib": round(peak_allocated, 4),
            "cuda_peak_reserved_mib": round(peak_reserved, 4),
            "cuda_peak_allocated_above_start_mib": round(max(0.0, peak_allocated - before["cuda_memory_allocated_mib"]), 4),
            "cuda_peak_reserved_above_start_mib": round(max(0.0, peak_reserved - before["cuda_memory_reserved_mib"]), 4),
        })
        return result
    except (ImportError, RuntimeError, AssertionError, AttributeError):
        return {}
