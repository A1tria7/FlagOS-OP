"""Cambricon MLU matmul backend using the shared Triton dot kernel."""
from __future__ import annotations

import math
from functools import lru_cache
from importlib.util import find_spec

import torch
import triton
import triton.language as tl

from .._shape import matmul_backward, matrix_inputs, restore_output

PLATFORM = "mlu590"
SUPPORTED_DEVICE_TYPES = ("mlu",)
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@lru_cache(maxsize=1)
def has_mlu_stack() -> bool:
    if find_spec("torch_mlu") is None:
        return False
    try:
        import torch_mlu  # noqa: F401
    except (ImportError, RuntimeError, OSError):
        return False
    return bool(hasattr(torch, "mlu") and torch.mlu.is_available())


@triton.jit(do_not_specialize=["K"])
def _matmul_kernel(A, B, C, M, N, K,
                   sab, sam, sak, sbb, sbk, sbn, scb, scm, scn,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0)
    batch = tl.program_id(1)
    tiles_n = tl.cdiv(N, BN)
    rows = (tile // tiles_n) * BM + tl.arange(0, BM)
    cols = (tile % tiles_n) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for step in range(tl.cdiv(K, BK)):
        k = step * BK + ks
        a = tl.load(
            A + batch * sab + rows[:, None] * sam + k[None, :] * sak,
            mask=(rows[:, None] < M) & (k[None, :] < K), other=0,
        )
        b = tl.load(
            B + batch * sbb + k[:, None] * sbk + cols[None, :] * sbn,
            mask=(k[:, None] < K) & (cols[None, :] < N), other=0,
        )
        acc += tl.dot(a, b)
    tl.store(
        C + batch * scb + rows[:, None] * scm + cols[None, :] * scn,
        acc.to(C.dtype.element_ty),
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


def _validate(a: torch.Tensor, b: torch.Tensor) -> None:
    if not has_mlu_stack():
        raise RuntimeError("matmul_mlu requires an available torch_mlu device")
    if a.device.type != "mlu" or b.device.type != "mlu":
        raise RuntimeError("matmul_mlu requires MLU tensors")
    if a.device != b.device or a.dtype != b.dtype:
        raise RuntimeError("matmul inputs must have the same device and dtype")
    if a.dtype not in SUPPORTED_DTYPES:
        raise TypeError(
            f"matmul_mlu supports float32/float16/bfloat16; got {a.dtype}"
        )


def matmul_mlu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    _validate(a, b)
    left, right, batch_shape, a_vector, b_vector = matrix_inputs(a, b)
    m, k, n = left.shape[-2], left.shape[-1], right.shape[-1]
    batches = math.prod(batch_shape)
    out_shape = batch_shape + (m, n)
    if batches == 0 or m == 0 or n == 0:
        return restore_output(
            torch.empty(out_shape, device=a.device, dtype=a.dtype),
            a_vector, b_vector,
        )
    if k == 0:
        return restore_output(
            torch.zeros(out_shape, device=a.device, dtype=a.dtype),
            a_vector, b_vector,
        )

    left = left.reshape(batches, m, k)
    right = right.reshape(batches, k, n)
    if any(size > 1 and stride == 0 for size, stride in
           zip(left.shape[-2:], left.stride()[-2:])):
        left = left.contiguous()
    if any(size > 1 and stride == 0 for size, stride in
           zip(right.shape[-2:], right.stride()[-2:])):
        right = right.contiguous()

    out = torch.empty((batches, m, n), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(m, 32) * triton.cdiv(n, 32), batches)
    # Bind the device directly. Importing the whole FlagGems runtime during
    # an EngineCore forward may trigger unrelated backend discovery.
    with torch.mlu.device(a.device):
        _matmul_kernel[grid](
            left, right, out, m, n, k,
            *left.stride(), *right.stride(), *out.stride(),
            BM=32, BN=32, BK=32, num_warps=4,
        )
    return restore_output(out.reshape(out_shape), a_vector, b_vector)


def matmul_backward_mlu(a: torch.Tensor, b: torch.Tensor,
                        grad_output: torch.Tensor,
                        need_a: bool = True, need_b: bool = True):
    return matmul_backward(
        a, b, grad_output, matmul_mlu, need_a, need_b
    )


def supports(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.device.type == b.device.type == "mlu"
        and a.device == b.device
        and a.layout == b.layout == torch.strided
        and a.dtype == b.dtype
        and a.dtype in SUPPORTED_DTYPES
    )
