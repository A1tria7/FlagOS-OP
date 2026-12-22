"""Cambricon MLU590 linear backend.

线性层按 ATen 的原生形态做 add/mm 组合，底层 GEMM 交给 MLU 原生实现；
不调用 ``aten::linear``，因此注册在 ``AutogradPrivateUse1`` /
``PrivateUse1`` 后不会递归。
"""
from __future__ import annotations

import math
from importlib.util import find_spec

import torch

PLATFORM = "mlu590"
SUPPORTED_DEVICE_TYPES = ("mlu",)
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_HAS_MLU_STACK = None


def _has_mlu_stack() -> bool:
    global _HAS_MLU_STACK
    if _HAS_MLU_STACK is None:
        if find_spec("torch_mlu") is None:
            _HAS_MLU_STACK = False
        else:
            try:
                import torch_mlu  # noqa: F401

                _HAS_MLU_STACK = bool(
                    hasattr(torch, "mlu") and torch.mlu.is_available()
                )
            except (ImportError, RuntimeError, OSError):
                _HAS_MLU_STACK = False
    return _HAS_MLU_STACK


def _device_is_mlu(device: torch.device) -> bool:
    return device.type in SUPPORTED_DEVICE_TYPES and _has_mlu_stack()


def _validate(input: torch.Tensor, weight: torch.Tensor,
              bias: torch.Tensor | None) -> None:
    if not _has_mlu_stack():
        raise RuntimeError("linear_mlu requires a usable torch_mlu device")
    for name, tensor in (("input", input), ("weight", weight), ("bias", bias)):
        if tensor is None:
            continue
        if not _device_is_mlu(tensor.device):
            raise RuntimeError(f"linear_mlu {name} must be on an MLU device")
        if tensor.dtype not in SUPPORTED_DTYPES:
            raise TypeError(f"linear_mlu does not support {name}.dtype={tensor.dtype}")
        if tensor.dtype != input.dtype:
            raise RuntimeError("linear_mlu inputs must have the same dtype")


def _linear_route(input: torch.Tensor, weight: torch.Tensor,
                  bias: torch.Tensor | None = None) -> torch.Tensor:
    """Compose linear from differently named ATen operations."""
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
            return torch.dot(input, weight)
        rows = math.prod(input.shape[:-1])
        if input.dim() == 2:
            return torch.mv(input, weight)
        return torch.mv(input.reshape(rows, weight.shape[0]), weight).reshape(
            input.shape[:-1]
        )
    if input.shape[-1] != weight.shape[1]:
        out = torch.matmul(input, weight.t())
        return out if bias is None else out + bias

    rows = math.prod(input.shape[:-1])
    out_features = weight.shape[0]
    out_shape = input.shape[:-1] + (out_features,)
    if rows == 0 or out_features == 0:
        out = torch.empty(out_shape, device=input.device, dtype=input.dtype)
        return out if bias is None else out + bias
    input_2d = input.reshape(rows, input.shape[-1])
    if not input_2d.is_contiguous():
        input_2d = input_2d.contiguous()
    weight_t = weight.t()
    if not weight_t.is_contiguous():
        weight_t = weight_t.contiguous()
    if input.shape[-1] == 0:
        out_2d = torch.zeros(
            (rows, out_features), device=input.device, dtype=input.dtype
        )
    else:
        out_2d = torch.mm(input_2d, weight_t)
    if bias is not None:
        out_2d = out_2d + bias
    return out_2d.reshape(out_shape)


def linear(input: torch.Tensor, weight: torch.Tensor,
           bias: torch.Tensor | None = None) -> torch.Tensor:
    _validate(input, weight, bias)
    return _linear_route(input, weight, bias)


linear_direct = linear
