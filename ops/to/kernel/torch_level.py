# torch 级实现: 不产生新设备码，用原生 Tensor.to / aten::to 表达。
#
# Daizijian258 2026-12-25-fix 新增 aten::to torch 级对照实现
# # Daizijian258 <Fighter141@users.noreply.github.com>
from __future__ import annotations

from typing import Optional

import torch


def to_torch(
    self: torch.Tensor,
    *,
    dtype: Optional[torch.dtype] = None,
    layout: Optional[torch.layout] = None,
    device: Optional[torch.device] = None,
    pin_memory: Optional[bool] = None,
    non_blocking: bool = False,
    copy: bool = False,
    memory_format: Optional[torch.memory_format] = None,
    other: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """与 reference 同语义的原生 Tensor.to 对照实现。"""
    if not isinstance(self, torch.Tensor):
        raise TypeError(f"to() expects a Tensor, got {type(self)}")
    if other is not None:
        return self.to(other, non_blocking=non_blocking, copy=copy, memory_format=memory_format)
    if layout is not None or pin_memory is not None:
        return torch.ops.aten.to.dtype_layout(
            self,
            dtype=dtype,
            layout=layout,
            device=device,
            pin_memory=pin_memory,
            non_blocking=non_blocking,
            copy=copy,
            memory_format=memory_format,
        )
    if device is None:
        if dtype is None:
            return torch.ops.aten.to.dtype_layout(
                self,
                non_blocking=non_blocking,
                copy=copy,
                memory_format=memory_format,
            )
        return self.to(dtype=dtype, non_blocking=non_blocking, copy=copy, memory_format=memory_format)
    return self.to(
        device=device,
        dtype=dtype,
        non_blocking=non_blocking,
        copy=copy,
        memory_format=memory_format,
    )
