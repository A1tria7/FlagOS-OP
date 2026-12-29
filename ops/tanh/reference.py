"""``aten::tanh`` 的高精度语义参考实现。"""
from __future__ import annotations

import torch

# wt-2026-12-13-fix
# wt <liyanze1560495@hotmail.com>


def tanh_reference(x: torch.Tensor) -> torch.Tensor:
    """低精度和整数输入在 fp32 中计算，再匹配 ATen 输出 dtype。"""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"tanh expects a Tensor, got {type(x)!r}")
    if x.is_complex() or x.dtype == torch.float64:
        return torch.tanh(x)
    out = torch.tanh(x.float())
    return out.to(x.dtype) if x.is_floating_point() else out
