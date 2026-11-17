"""Shape-generic micro-kernel search space (DietCode §3.1).

Configs are enumerated from hardware limits only; no problem shape is consulted,
so the same space serves every shape of a dynamic workload. Enumeration is pure
Python and takes a ``limits`` dict so it runs and is tested on CPU.
"""

from dataclasses import dataclass
import itertools
from typing import Any, Iterable, Mapping

from .contracts import KernelConfig

WARP_SIZE = 32

# Tile sizes are multiples of 16 for FP16 tensor cores. BK=128 is left out: on the
# laptop policy check (888 configs x 12 sweep shapes) it never beat BK<=64 by more
# than 0.2%, while dropping BK=16 or 5 stages cost up to 1.2-1.6x on small shapes.
DEFAULT_CHOICES: dict[str, tuple[int, ...]] = {
    "block_m": (16, 32, 64, 128, 256),
    "block_n": (16, 32, 64, 128, 256),
    "block_k": (16, 32, 64),
    "num_warps": (2, 4, 8),
    "num_stages": (2, 3, 4, 5),
}

# Fallback H100 values, used only when no device is queried.
H100_LIMITS: dict[str, int] = {
    "max_shared_mem": 232448,  # opt-in shared memory per block (227 KiB)
    "max_threads_per_block": 1024,
    "num_sms": 132,
    "max_regs_per_sm": 65536,
    "max_shared_mem_per_sm": 233472,
    "max_threads_per_sm": 2048,
}


@dataclass(frozen=True)
class SpacePolicy:
    """Pruning thresholds that are judgment calls rather than hard limits.

    ``max_acc_per_thread`` bounds FP32 accumulator registers per thread, leaving
    room for operand fragments and addresses below the 255-register cap.
    ``min_acc_per_thread`` drops configs where warps own almost no outputs (e.g. a
    16x16 tile on 8 warps). It is kept low because 16x16 tiles on 2 warps (4 per
    thread) were the fastest configs for tiny BMMs in the laptop policy check.
    """

    dtype_bytes: int = 2
    max_acc_per_thread: int = 128
    min_acc_per_thread: int = 4


def shared_memory_bytes(config: KernelConfig, dtype_bytes: int = 2) -> int:
    """Estimated pipelined A/B tile buffers; the compiled kernel may differ slightly."""
    tile_elems = config.block_m * config.block_k + config.block_k * config.block_n
    return tile_elems * dtype_bytes * config.num_stages


def accumulators_per_thread(config: KernelConfig) -> float:
    return config.block_m * config.block_n / (WARP_SIZE * config.num_warps)


def rejection_reason(config: KernelConfig, limits: Mapping[str, int],
                     policy: SpacePolicy = SpacePolicy()) -> str | None:
    """Return why ``config`` is outside the space, or None if it is valid."""
    if any(v % 16 for v in (config.block_m, config.block_n, config.block_k)):
        return "tile sizes must be multiples of 16"
    if WARP_SIZE * config.num_warps > limits["max_threads_per_block"]:
        return "too many threads per block"
    if shared_memory_bytes(config, policy.dtype_bytes) > limits["max_shared_mem"]:
        return "shared memory exceeds limit"
    acc = accumulators_per_thread(config)
    if acc > policy.max_acc_per_thread:
        return "too many accumulator registers per thread"
    if acc < policy.min_acc_per_thread:
        return "too little work per thread"
    return None


def enumerate_configs(limits: Mapping[str, int] = H100_LIMITS,
                      choices: Mapping[str, Iterable[int]] | None = None,
                      policy: SpacePolicy = SpacePolicy()) -> list[KernelConfig]:
    """All valid configs in a deterministic order (by block_m, block_n, block_k, warps, stages)."""
    missing = {"max_shared_mem", "max_threads_per_block"} - set(limits)
    if missing:
        raise ValueError(f"limits is missing {sorted(missing)}")
    merged = dict(DEFAULT_CHOICES) | dict(choices or {})
    if set(merged) != set(DEFAULT_CHOICES):
        raise ValueError(f"unknown choice keys: {sorted(set(merged) - set(DEFAULT_CHOICES))}")
    fields = ("block_m", "block_n", "block_k", "num_warps", "num_stages")
    configs = []
    for values in itertools.product(*(sorted(set(merged[f])) for f in fields)):
        config = KernelConfig(*values)
        if rejection_reason(config, limits, policy) is None:
            configs.append(config)
    return configs


def device_limits(device: Any = None) -> dict[str, int]:
    """Query limits for a CUDA device (requires torch; uses Triton when available)."""
    import torch

    index = torch.device(device).index if device is not None else None
    if index is None:
        index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    max_shared = getattr(props, "shared_memory_per_block_optin", None)
    try:
        import triton

        triton_props = triton.runtime.driver.active.utils.get_device_properties(index)
        max_shared = triton_props["max_shared_mem"]
    except Exception:  # Triton missing or its driver API changed; fall back to torch.
        pass
    if not max_shared:
        raise RuntimeError("could not determine opt-in shared memory per block")
    return {
        "max_shared_mem": int(max_shared),
        "max_threads_per_block": 1024,  # fixed on every CUDA architecture since sm_20
        "num_sms": int(props.multi_processor_count),
        "max_regs_per_sm": int(getattr(props, "regs_per_multiprocessor", 65536)),
        # Older torch builds lack these; the block opt-in limit is 1 KiB below the SM's.
        "max_shared_mem_per_sm": int(getattr(props, "shared_memory_per_multiprocessor", 0)
                                     or int(max_shared) + 1024),
        "max_threads_per_sm": int(getattr(props, "max_threads_per_multi_processor", 2048)),
    }
