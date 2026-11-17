"""Measure one (config, problem) pair: compile, correctness, and timings (plan §2).

Two latencies are recorded per pair:
- ``kernel_us``: CUDA-graph replay of back-to-back launches, divided by the launch
  count. This removes the CPU launch gap, so the cost model is fit on kernel time.
- ``call_us``: CUDA events around each Python call, as in ``benchmark.py``.
Inputs stay resident between repeats, so both are warm-L2 timings.

Kernels come from a ``KernelBackend``:
- ``person1`` (default): ``dietcode.kernels.make_candidates``, the team kernel.
  It currently accepts only part of the search space (see ``accepts``).
- ``standin``: ``dietcode.triton_kernels``, which accepts every config. It is
  used to check the search-space policy over configs the team kernel rejects.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache
import math
import statistics
import time
from typing import Any, Callable

from .benchmark import measure_latency
from .contracts import KernelConfig, Problem
from .cost_model import config_key, is_aligned

TARGET_GRAPH_US = 2000.0  # replay length per sample; amortizes event resolution


@dataclass(frozen=True)
class KernelBackend:
    name: str
    accepts: Callable[[KernelConfig], bool]
    launch: Callable[[KernelConfig, Any, Any], Any]  # (config, a, b) -> a @ b
    jit_function: Any  # Triton JITFunction, read for n_regs / shared memory


@lru_cache(maxsize=None)
def get_backend(name: str = "person1") -> KernelBackend:
    if name == "person1":
        from .kernels import _triton, _validate_config, make_candidates

        @lru_cache(maxsize=None)
        def candidate(config):
            return make_candidates([config])[0]

        def accepts(config):
            try:
                _validate_config(config)
                return True
            except ValueError:
                return False

        return KernelBackend(name, accepts, lambda c, a, b: candidate(c).launch(a, b), _triton._matmul)
    if name == "standin":
        from . import triton_kernels

        return KernelBackend(name, lambda c: True, lambda c, a, b: triton_kernels.matmul(a, b, c)[0],
                             triton_kernels._matmul_kernel)
    raise ValueError(f"unknown kernel backend {name!r}; use person1 or standin")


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


# (backend, config, aligned) -> compiled resources; filled when a call compiles.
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
                   backend: str = "person1", warmup: int = 5, repeats: int = 20) -> dict:
    """One JSON-serializable record; errors are recorded, not raised."""
    kernel = get_backend(backend)
    a, b, reference = inputs
    record: dict[str, Any] = {
        "problem": asdict(problem), "config": asdict(config), "config_name": config_key(config),
        "backend": backend,
    }
    if not kernel.accepts(config):
        record.update(ok=False, error_type="Unsupported", error=f"{backend} kernel rejects this config")
        return record
    before = {id(k) for k in _compiled_kernels(kernel.jit_function)}
    try:
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = kernel.launch(config, a, b)
        torch.cuda.synchronize()
        record["first_call_ms"] = (time.perf_counter() - start) * 1000
    except Exception as exc:  # OutOfResources, compiler errors, launch failures
        record.update(ok=False, error_type=type(exc).__name__, error=str(exc)[:500])
        return record
    key = (backend, config, is_aligned(problem))
    new = [k for k in _compiled_kernels(kernel.jit_function) if id(k) not in before]
    if new:
        _RESOURCES[key] = _resources_of(new[-1])
    elif key not in _RESOURCES:
        # Compiled before this process measured it (e.g. by another test or caller).
        # Only trust an unambiguous match; otherwise the cost model estimates.
        matches = _matching_kernels(_compiled_kernels(kernel.jit_function), config)
        if len(matches) == 1:
            _RESOURCES[key] = _resources_of(matches[0])
    record["compiled"] = bool(new)
    record.update(_RESOURCES.get(key, {"n_regs": None, "n_spills": None, "shared_bytes": None}))

    max_err = (out.float() - reference).abs().max().item()
    tolerance = 1e-2 * math.sqrt(problem.k) + 1e-2 * reference.abs().max().item()
    record["max_abs_err"] = max_err
    record["correct"] = bool(math.isfinite(max_err) and max_err <= tolerance)

    call_ms = measure_latency(torch, lambda x, y: kernel.launch(config, x, y), a, b, warmup, repeats)
    record["call_us"] = [t * 1000 for t in call_ms]
    record["call_us_median"] = statistics.median(record["call_us"])
    record["kernel_us"] = graph_latency_us(
        torch, lambda: kernel.launch(config, a, b), record["call_us_median"], repeats)
    record["kernel_us_median"] = statistics.median(record["kernel_us"])
    record["ok"] = record["correct"]
    return record
