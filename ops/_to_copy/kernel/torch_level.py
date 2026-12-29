# torch 级实现: 不产生新设备码，用原生 ATen 原语表达 _to_copy。
#
# Daizijian258 2026-12-25-fix 新增 aten::_to_copy torch 级对照实现
# # Daizijian258 <Fighter141@users.noreply.github.com>
from __future__ import annotations

from typing import Optional

import torch


def _to_copy_torch(
    self: torch.Tensor,
    *,
    dtype: Optional[torch.dtype] = None,
    layout: Optional[torch.layout] = None,
    device: Optional[torch.device] = None,
    pin_memory: Optional[bool] = None,
    non_blocking: bool = False,
    memory_format: Optional[torch.memory_format] = None,
) -> torch.Tensor:
    """与 reference 同语义的 ATen 原生调用对照。"""
    if not isinstance(self, torch.Tensor):
        raise TypeError(f"_to_copy expects a Tensor, got {type(self)}")
    return torch.ops.aten._to_copy.default(
        self,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        non_blocking=non_blocking,
        memory_format=memory_format,
    )
