"""由 PyTorch 基础算子组合得到的 tanh 可读基线。"""
from __future__ import annotations

import torch

# wt-2026-12-13-fix
# wt <liyanze1560495@hotmail.com>


def tanh_torch(x: torch.Tensor) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"tanh expects a Tensor, got {type(x)!r}")
    if x.is_complex() or x.dtype == torch.float64:
        return torch.tanh(x)
    x_fp32 = x.float()
    # 只作为组合级交叉参考；绝对值形式避免负大值先下溢，零值回传输入
    # 以保留 IEEE -0.0。
    magnitude = 1.0 - 2.0 / (torch.exp(2.0 * x_fp32.abs()) + 1.0)
    out = torch.where(x_fp32 < 0, -magnitude, magnitude)
    out = torch.where(x_fp32 == 0, x_fp32, out)
    return out.to(x.dtype) if x.is_floating_point() else out
