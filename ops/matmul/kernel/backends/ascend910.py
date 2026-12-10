"""Ascend 910 adapter for the shared matmul backend interface."""
from __future__ import annotations

import torch

from .._shape import matmul_backward
from ..ascend910 import (
    _device_is_ascend,
    _has_ascend_stack,
    matmul as matmul_ascend_forward,
    matmul_ppu_direct as matmul_ascend_direct,
)

PLATFORM = "ascend910"
SUPPORTED_DEVICE_TYPES = ("npu",)


def has_ascend_stack() -> bool:
    return _has_ascend_stack()


def matmul_ascend(a, b):
    return matmul_ascend_forward(a, b)


def matmul_backward_ascend(a, b, grad_output, need_a=True, need_b=True):
    return matmul_backward(
        a, b, grad_output, matmul_ascend, need_a, need_b
    )


def supports(a, b) -> bool:
    return (
        has_ascend_stack()
        and a.device == b.device
        and a.layout == b.layout == torch.strided
        and a.dtype == b.dtype
        and _device_is_ascend(a.device)
    )
