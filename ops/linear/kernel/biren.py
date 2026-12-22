"""Biren Biren166M linear backend using the SUPA 2-D matrix-multiply primitive."""
from __future__ import annotations

import math
from functools import lru_cache
from importlib.util import find_spec

import torch

PLATFORM = "biren"
SUPPORTED_DEVICE_TYPES = ("supa",)
SUPPORTED_DTYPES = (torch.float32, torch.bfloat16)


@lru_cache(maxsize=1)
def _has_biren_stack() -> bool:
    if find_spec("torch_br") is None or find_spec("br_generator") is None:
        return False
    try:
        import br_generator  # noqa: F401
        import torch_br  # noqa: F401
    except (ImportError, RuntimeError, OSError):
        return False
    return True


def _device_is_biren(device: torch.device) -> bool:
    return device.type in SUPPORTED_DEVICE_TYPES and _has_biren_stack()


def _validate(input: torch.Tensor, weight: torch.Tensor,
              bias: torch.Tensor | None) -> None:
    if not _has_biren_stack():
        raise RuntimeError("linear_biren requires the Biren torch_br runtime")
    for name, tensor in (("input", input), ("weight", weight), ("bias", bias)):
        if tensor is None:
            continue
        if not _device_is_biren(tensor.device):
            raise RuntimeError(f"linear_biren {name} must be on a SUPA device")
        if tensor.dtype not in SUPPORTED_DTYPES:
            raise TypeError(
                f"linear_biren does not support {name}.dtype={tensor.dtype}"
            )
        if tensor.dtype != input.dtype:
            raise RuntimeError("linear_biren inputs must have the same dtype")


_MAX_VENDOR_DIM = 8192


def _vendor_mm_core(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a.contiguous()
    b = b.contiguous()
    m, k, n = a.shape[0], a.shape[1], b.shape[1]
    if m == 0 or n == 0:
        return torch.empty((m, n), device=a.device, dtype=a.dtype)
    if k == 0:
        return torch.zeros((m, n), device=a.device, dtype=a.dtype)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    with torch.no_grad():
        try:
            return torch.ops.supa.br_matmul_with_output(a, b, False, False, out)
        except RuntimeError as exc:
            message = str(exc)
            if (
                "SimplyMemCpyAsync" in message
                or "different mem_arch" in message
                or "_matchExprByCostFunc failed" in message
                or "BR TORCH INTERNAL" in message
            ):
                return torch.mm(a, b)
            raise


def _tiled_mm_2d(a: torch.Tensor, b: torch.Tensor, mm) -> torch.Tensor:
    """Bound vendor 2-D matrix operands to the BR10x per-call limit."""
    a = a.contiguous()
    b = b.contiguous()
    m, k, n = a.shape[0], a.shape[1], b.shape[1]
    if m == 0 or n == 0:
        return torch.empty((m, n), device=a.device, dtype=a.dtype)
    if k == 0:
        return torch.zeros((m, n), device=a.device, dtype=a.dtype)
    row_chunks = []
    for r in range(0, m, _MAX_VENDOR_DIM):
        a_chunk = a[r:r + _MAX_VENDOR_DIM].contiguous()
        col_chunks = [
            mm(a_chunk, b[:, c:c + _MAX_VENDOR_DIM].contiguous())
            for c in range(0, n, _MAX_VENDOR_DIM)
        ]
        row_chunks.append(
            col_chunks[0] if len(col_chunks) == 1
            else torch.cat(col_chunks, dim=1)
        )
    return row_chunks[0] if len(row_chunks) == 1 else torch.cat(row_chunks, dim=0)


def _vendor_mm_2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _tiled_mm_2d(a, b, _vendor_mm_core)


def _linear_route(input: torch.Tensor, weight: torch.Tensor,
                  bias: torch.Tensor | None = None, *, mm=None) -> torch.Tensor:
    mm = mm or torch.mm
    if input.dim() == 0 or weight.dim() == 0:
        raise RuntimeError(
            "both arguments to linear need to be at least 1D, but they are "
            f"{input.dim()}D and {weight.dim()}D"
        )
    if weight.dim() == 1:
        if bias is not None:
            raise RuntimeError("mat2 must be a matrix, got 1-D tensor")
        if input.shape[-1] != weight.shape[0]:
            raise RuntimeError(
                f"mat1 and mat2 shapes cannot be multiplied "
                f"({input.shape[-1]} and {weight.shape[0]})"
            )
        if input.dim() == 1:
            return mm(input.reshape(1, -1), weight.reshape(-1, 1)).reshape(())
        rows = math.prod(input.shape[:-1])
        return mm(
            input.reshape(rows, weight.shape[0]), weight.reshape(-1, 1)
        ).reshape(input.shape[:-1])
    if weight.dim() != 2:
        raise RuntimeError("weight must be a 1D or 2D tensor")
    if input.shape[-1] != weight.shape[1]:
        out = torch.matmul(input, weight.t())
        return out if bias is None else out + bias

    rows = math.prod(input.shape[:-1])
    out_shape = input.shape[:-1] + (weight.shape[0],)
    weight_t = weight.t()
    if rows == 0 or weight.shape[0] == 0:
        out = torch.empty(out_shape, device=input.device, dtype=input.dtype)
        return out if bias is None else out + bias
    out_2d = mm(input.reshape(rows, input.shape[-1]), weight_t)
    if bias is not None:
        out_2d = out_2d + bias
    return out_2d.reshape(out_shape)


def linear(input: torch.Tensor, weight: torch.Tensor,
           bias: torch.Tensor | None = None) -> torch.Tensor:
    _validate(input, weight, bias)
    return _linear_route(input, weight, bias, mm=_vendor_mm_2d)


def _linear_backward_route(grad_out, input, weight, needs_input_grad,
                           has_bias, mm):
    matrix_weight = weight.reshape(1, -1) if weight.dim() == 1 else weight
    rows = math.prod(input.shape[:-1])
    input_2d = input.reshape(rows, input.shape[-1])
    grad_2d = grad_out.reshape(rows, matrix_weight.shape[0])
    grad_input = grad_weight = grad_bias = None
    if needs_input_grad[0]:
        grad_input = mm(grad_2d, matrix_weight).reshape(input.shape)
    if needs_input_grad[1]:
        grad_weight = mm(grad_2d.t(), input_2d)
        if weight.dim() == 1:
            grad_weight = grad_weight.reshape(weight.shape)
    if has_bias and needs_input_grad[2]:
        grad_bias = grad_2d.sum(0)
    return grad_input, grad_weight, grad_bias


def linear_backward(grad_out, input, weight, needs_input_grad, has_bias):
    return _linear_backward_route(
        grad_out, input, weight, needs_input_grad, has_bias, _vendor_mm_2d
    )


linear_direct = linear
