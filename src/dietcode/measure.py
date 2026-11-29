"""Measure one (config, problem) pair: compile, correctness, and timings (plan §2).

Two latencies are recorded per pair:
- ``kernel_us``: CUDA-graph replay of back-to-back launches, divided by the launch
  count. This removes the CPU launch gap, so the cost model is fit on kernel time.
- ``call_us``: CUDA events around each Python call, as in ``benchmark.py``.
Inputs stay resident between repeats, so both are warm-L2 timings.

Kernels are Person 1's ``dietcode.kernels`` candidates. Configs they reject
(see ``kernel_accepts``) are recorded as ``Unsupported``.
"""

from dataclasses import asdict
from functools import lru_cache
import math
import statistics
import time
from typing import Any

from .benchmark import measure_latency
from .contracts import KernelCandidate, KernelConfig, Problem
from .cost_model import alignment_class, config_key

TARGET_GRAPH_US = 2000.0  # replay length per sample; amortizes event resolution


def kernel_accepts(config: KernelConfig) -> bool:
    """Whether Person 1's kernel supports this config (it limits tiles, warps, stages)."""
    from .kernels import _validate_config

    try:
        _validate_config(config)
        return True
    except ValueError:
        return False


@lru_cache(maxsize=None)
def _candidate(config: KernelConfig) -> KernelCandidate:
    from .kernels import make_candidates

    return make_candidates([config])[0]


def _jit_function():
    """Person 1's Triton JITFunction, whose cache holds n_regs / shared memory."""
    from .kernels import _triton

    return _triton._matmul


def _compiled_kernels(jit_function) -> list:
    """Compiled kernels in a JITFunction's cache (Triton 3.2+ and <= 3.1 layouts)."""
    kernels = []
    for entry in (getattr(jit_function, "device_caches", None) or {}).values():
        kernels += list(entry[0].values())
    cache = getattr(jit_function, "cache", None)
    if isinstance(cache, dict):
        for entry in cache.values():
            if isinstance(entry, dict):
                kernels += list(entry.values())
    return kernels


# (config, alignment class) -> compiled resources; filled when a call compiles.
_RESOURCES: dict[tuple, dict] = {}


def _matching_kernels(kernels, config: KernelConfig) -> list:
    """Cached kernels compiled for ``config`` (same warps, stages and block constants)."""
    from collections import Counter

    want = Counter((config.block_m, config.block_n, config.block_k))
    matches = []
    for kernel in kernels:
        meta = getattr(kernel, "metadata", None)
        constants = getattr(getattr(kernel, "src", None), "constants", None) or {}
        if (getattr(meta, "num_warps", None) == config.num_warps
                and getattr(meta, "num_stages", None) == config.num_stages
                and not want - Counter(v for v in constants.values() if isinstance(v, int))):
            matches.append(kernel)
    return matches


def _resources_of(kernel) -> dict:
    return {"n_regs": getattr(kernel, "n_regs", None), "n_spills": getattr(kernel, "n_spills", None),
            "shared_bytes": getattr(getattr(kernel, "metadata", None), "shared", None)}


def make_inputs(torch, problem: Problem, device) -> tuple[Any, Any, Any]:
    """Random inputs plus an FP32 reference result."""
    dtype = getattr(torch, problem.dtype)
    a_shape, b_shape = problem.input_shapes
    a = torch.randn(a_shape, device=device, dtype=dtype)
    b = torch.randn(b_shape, device=device, dtype=dtype)
    return a, b, torch.matmul(a.float(), b.float())


def graph_latency_us(torch, launch, warm_us: float, repeats: int) -> list[float]:
    """Per-launch kernel time from CUDA-graph replays of ``launch``."""
    inner = max(1, min(200, math.ceil(TARGET_GRAPH_US / max(warm_us, 1.0))))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):  # warm up on a side stream before capture
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(inner):
            launch()
    graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000 / inner)
    del graph
    return samples


def measure_config(torch, config: KernelConfig, problem: Problem, inputs, *,
                   warmup: int = 5, repeats: int = 20) -> dict:
    """One JSON-serializable record; errors are recorded, not raised."""
    a, b, reference = inputs
    record: dict[str, Any] = {
        "problem": asdict(problem), "config": asdict(config), "config_name": config_key(config),
    }
    if not kernel_accepts(config):
        record.update(ok=False, error_type="Unsupported", error="dietcode.kernels rejects this config")
        return record
    launch = _candidate(config).launch
    jit_function = _jit_function()
    before = {id(k) for k in _compiled_kernels(jit_function)}
    try:
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = launch(a, b)
        torch.cuda.synchronize()
        record["first_call_ms"] = (time.perf_counter() - start) * 1000
    except Exception as exc:  # OutOfResources, compiler errors, launch failures
        record.update(ok=False, error_type=type(exc).__name__, error=str(exc)[:500])
        return record
    key = (config, alignment_class(problem))
    new = [k for k in _compiled_kernels(jit_function) if id(k) not in before]
    if new:
        _RESOURCES[key] = _resources_of(new[-1])
    elif key not in _RESOURCES:
        # Compiled before this process measured it (e.g. by another test or caller).
        # Only trust an unambiguous match; otherwise the cost model estimates.
        matches = _matching_kernels(_compiled_kernels(jit_function), config)
        if len(matches) == 1:
            _RESOURCES[key] = _resources_of(matches[0])
    record["compiled"] = bool(new)
    record.update(_RESOURCES.get(key, {"n_regs": None, "n_spills": None, "shared_bytes": None}))

    try:
        torch.testing.assert_close(out, reference.to(a.dtype), rtol=1e-2, atol=1e-2)
    except AssertionError as exc:
        record.update(ok=False, correct=False, error_type="IncorrectResult", error=str(exc)[:500])
        return record
    record["max_abs_err"] = (out.float() - reference).abs().max().item()
    record["correct"] = True

    try:
        call_ms = measure_latency(torch, launch, a, b, warmup, repeats)
        record["call_us"] = [t * 1000 for t in call_ms]
        record["call_us_median"] = statistics.median(record["call_us"])
        record["kernel_us"] = graph_latency_us(
            torch, lambda: launch(a, b), record["call_us_median"], repeats)
        record["kernel_us_median"] = statistics.median(record["kernel_us"])
    except Exception as exc:  # e.g. CUDA-graph capture failed after a correct launch
        record.update(ok=False, error_type=type(exc).__name__, error=str(exc)[:500])
        return record
    record["ok"] = True
    return record
