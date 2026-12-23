"""Biren SUPA matmul backend using the vendor 2-D matrix-multiply primitive."""
from __future__ import annotations

import math
from functools import lru_cache
from importlib.util import find_spec

import torch

from .._shape import _matmul_route, matmul_backward, matrix_inputs, restore_output

PLATFORM = "biren"
SUPPORTED_DEVICE_TYPES = ("supa",)
SUPPORTED_DTYPES = (torch.float32, torch.bfloat16)


@lru_cache(maxsize=1)
def has_biren_stack() -> bool:
    if find_spec("torch_br") is None or find_spec("br_generator") is None:
        return False
    try:
        import torch_br  # noqa: F401
        import br_generator  # noqa: F401
    except (ImportError, RuntimeError, OSError):
        return False
    return True


def _validate(a: torch.Tensor, b: torch.Tensor) -> None:
    if not has_biren_stack():
        raise RuntimeError("matmul_biren requires the Biren torch_br runtime")
    if a.device.type != "supa" or b.device.type != "supa":
        raise RuntimeError("matmul_biren requires SUPA tensors")
    if a.device != b.device or a.dtype != b.dtype:
        raise RuntimeError("matmul inputs must have the same device and dtype")
    if a.dtype not in SUPPORTED_DTYPES:
        raise TypeError(
            f"matmul_biren supports float32/bfloat16; got {a.dtype}"
        )


def _vendor_mm(a: torch.Tensor, b: torch.Tensor, trace=None) -> torch.Tensor:
    out = torch.empty((a.shape[-2], b.shape[-1]),
                      device=a.device, dtype=a.dtype)
    with torch.no_grad():
        try:
            result = torch.ops.supa.br_matmul_with_output(
                a, b, False, False, out
            )
            if trace is not None:
                trace["vendor_mm"] += 1
            return result
        except RuntimeError as exc:
            # torch_br 1.8 split-die runtime rejects some fused-linear output
            # layouts with "SimplyMemCpyAsync ... different mem_arch". The
            # ordinary 2-D mm entry remains a vendor-native fallback.
            if ("SimplyMemCpyAsync" not in str(exc)
                    and "different mem_arch" not in str(exc)
                    and "_matchExprByCostFunc failed" not in str(exc)):
                raise
            if trace is not None:
                trace["fallback"] = "torch.mm"
            return torch.mm(a, b)


def matmul_biren(a: torch.Tensor, b: torch.Tensor, *, trace=None) -> torch.Tensor:
    _validate(a, b)
    if trace is not None:
        trace.update(vendor_mm=0, fallback=None)
    # A single GEMM needs no broadcast, batch view or select. In particular
    # dA/dB have transposed inputs, so avoid the extra split-die batch views.
    if (1 <= a.ndim <= 2 and 1 <= b.ndim <= 2 and a.numel() and b.numel()
            and a.shape[-1] == b.shape[0]):
        left = a.unsqueeze(0) if a.ndim == 1 else a
        right = b.unsqueeze(1) if b.ndim == 1 else b
        try:
            result = _vendor_mm(left.contiguous(), right.contiguous(), trace)
        except RuntimeError as exc:
            if "BR TORCH INTERNAL" not in str(exc):
                raise
            if trace is not None:
                trace["fallback"] = "aten"
            return _matmul_route(a, b)
        return restore_output(result, a.ndim == 1, b.ndim == 1)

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

    try:
        left_batch = left.reshape(batches, m, k).contiguous()
        right_batch = right.reshape(batches, k, n).contiguous()
        if batches == 1:
            out = _vendor_mm(left_batch[0], right_batch[0], trace)
        else:
            # torch_br 1.8 cannot copy a vendor result into a split batch view.
            # Materialize each contiguous 2-D result, then stack outside vendor.
            out = torch.stack([
                _vendor_mm(left_batch[index], right_batch[index], trace)
                for index in range(batches)
            ])
    except RuntimeError as exc:
        if "BR TORCH INTERNAL" not in str(exc):
            raise
        # Fused-linear outputs can retain split-die metadata that the 2-D
        # vendor entry rejects. ATen's same-dtype mm/bmm decomposition keeps
        # the computation on the native Biren backend.
        if trace is not None:
            trace["fallback"] = "aten"
        out = _matmul_route(a, b)
        return restore_output(out, a_vector, b_vector)
    return restore_output(out.reshape(out_shape), a_vector, b_vector)


def matmul_backward_biren(a: torch.Tensor, b: torch.Tensor,
                          grad_output: torch.Tensor,
                          need_a: bool = True, need_b: bool = True):
    return matmul_backward(
        a, b, grad_output, matmul_biren, need_a, need_b
    )


def supports(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.device.type == b.device.type == "supa"
        and a.device == b.device
        and a.layout == b.layout == torch.strided
        and a.dtype == b.dtype
        and a.dtype in SUPPORTED_DTYPES
    )
