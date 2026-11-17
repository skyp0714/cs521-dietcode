"""Reference Triton GEMM/BMM micro-kernel that accepts every search-space config.

The team kernel is ``dietcode.kernels`` (Person 1); it currently accepts only
tiles of 16-64, 4/8 warps and 2-4 stages. This kernel has no such limits, so the
search-space policy check (``scripts/check_search_space.py --kernel standin``)
can measure configs the team kernel rejects.

Based on the Triton tutorial matmul, extended with a batch grid axis, arbitrary
strides, and masked loads/stores on M, N and K ("local padding", DietCode §4.1),
so one compiled config serves every shape. Requires Triton (GPU environments only).
"""

from typing import Any

import triton
import triton.language as tl

from .contracts import KernelCandidate, KernelConfig, Problem

GROUP_M = 8
SUPPORTED_DTYPES = {"float16", "bfloat16"}


@triton.jit
def _matmul_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    stride_ab, stride_am, stride_ak,
    stride_bb, stride_bk, stride_bn,
    stride_cb, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    # Grouped tile order for L2 reuse, as in the Triton tutorial.
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + batch * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + batch * stride_bb + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    mask_m = offs_m[:, None] < M
    mask_n = offs_n[None, :] < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_left = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=mask_m & (offs_k[None, :] < k_left), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_left) & mask_n, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c_ptrs = c_ptr + batch * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=mask_m & mask_n)


def _batched_strides(t: Any) -> tuple[int, int, int]:
    return (t.stride(0), t.stride(1), t.stride(2)) if t.ndim == 3 else (0, t.stride(0), t.stride(1))


def matmul(a: Any, b: Any, config: KernelConfig, out: Any = None) -> tuple[Any, Any]:
    """Compute ``a @ b`` with one config; return (output, compiled kernel handle).

    The compiled handle exposes ``n_regs``, ``n_spills`` and ``metadata.shared``
    for the measurement harness. Pass ``out`` to reuse a buffer (CUDA graphs).
    """
    import torch

    batch = a.shape[0] if a.ndim == 3 else 1
    m, k = a.shape[-2:]
    n = b.shape[-1]
    if out is None:
        shape = (batch, m, n) if a.ndim == 3 else (m, n)
        out = torch.empty(shape, device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(m, config.block_m) * triton.cdiv(n, config.block_n), batch)
    compiled = _matmul_kernel[grid](
        a, b, out, m, n, k, *_batched_strides(a), *_batched_strides(b), *_batched_strides(out),
        BLOCK_M=config.block_m, BLOCK_N=config.block_n, BLOCK_K=config.block_k, GROUP_M=GROUP_M,
        num_warps=config.num_warps, num_stages=config.num_stages,
    )
    return out, compiled


def config_name(config: KernelConfig) -> str:
    return (f"bm{config.block_m}_bn{config.block_n}_bk{config.block_k}"
            f"_w{config.num_warps}_s{config.num_stages}")


def _supports(problem: Problem, device: str, a_strides: tuple[int, ...], b_strides: tuple[int, ...]) -> bool:
    # Strides are passed to the kernel, so any layout is correct (not necessarily fast).
    return device.startswith("cuda") and problem.dtype in SUPPORTED_DTYPES and problem.batch <= 65535


def make_candidate(config: KernelConfig) -> KernelCandidate:
    """The agreed Person 1 factory signature, backed by the stand-in kernel."""
    return KernelCandidate(
        name=f"standin_{config_name(config)}", config=config, supports=_supports,
        launch=lambda a, b: matmul(a, b, config)[0],
    )
