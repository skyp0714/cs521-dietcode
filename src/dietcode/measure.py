"""Measure one (config, problem) pair: compile, correctness, and timings (plan §2).

Two latencies are recorded per pair:
- ``kernel_us``: CUDA-graph replay of back-to-back launches, divided by the launch
  count. This removes the CPU launch gap, so the cost model is fit on kernel time.
- ``call_us``: CUDA events around each Python call, as in ``benchmark.py``.
Inputs stay resident between repeats, so both are warm-L2 timings.
"""

from dataclasses import asdict
import math
import statistics
import time
from typing import Any

from .benchmark import measure_latency
from .contracts import KernelConfig, Problem

TARGET_GRAPH_US = 2000.0  # replay length per sample; amortizes event resolution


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
    from .triton_kernels import config_name, matmul

    a, b, reference = inputs
    record: dict[str, Any] = {
        "problem": asdict(problem), "config": asdict(config), "config_name": config_name(config),
    }
    try:
        torch.cuda.synchronize()
        start = time.perf_counter()
        out, compiled = matmul(a, b, config)
        torch.cuda.synchronize()
        record["first_call_ms"] = (time.perf_counter() - start) * 1000
    except Exception as exc:  # OutOfResources, compiler errors, launch failures
        record.update(ok=False, error_type=type(exc).__name__, error=str(exc)[:500])
        return record
    record["n_regs"] = getattr(compiled, "n_regs", None)
    record["n_spills"] = getattr(compiled, "n_spills", None)
    record["shared_bytes"] = getattr(getattr(compiled, "metadata", None), "shared", None)

    max_err = (out.float() - reference).abs().max().item()
    tolerance = 1e-2 * math.sqrt(problem.k) + 1e-2 * reference.abs().max().item()
    record["max_abs_err"] = max_err
    record["correct"] = bool(math.isfinite(max_err) and max_err <= tolerance)

    call_ms = measure_latency(torch, lambda x, y: matmul(x, y, config, out=out), a, b, warmup, repeats)
    record["call_us"] = [t * 1000 for t in call_ms]
    record["call_us_median"] = statistics.median(record["call_us"])
    record["kernel_us"] = graph_latency_us(
        torch, lambda: matmul(a, b, config, out=out), record["call_us_median"], repeats)
    record["kernel_us_median"] = statistics.median(record["kernel_us"])
    record["ok"] = record["correct"]
    return record
