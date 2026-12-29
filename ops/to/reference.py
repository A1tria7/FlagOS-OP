# to 语义参考实现——判卷标准，先于 kernel 编写。
#
# 语义 (aten::to.{dtype, device, other, dtype_layout}):
#   - copy=False 且目标 (dtype, device, layout, pin_memory, memory_format) 已满足时，
#     零拷贝返回 self 本身（out is self）；
#   - 否则分配新存储并完成类型转换、布局重排或跨设备传输（与 aten::_to_copy 一致）。
#
# Daizijian258 2026-12-25-fix 新增 aten::to 语义参考实现
# # Daizijian258 <Fighter141@users.noreply.github.com>
from __future__ import annotations

from typing import Optional

import torch


def to_reference(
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
    """原生 ``Tensor.to`` / ``aten::to.dtype_layout`` 参考实现（须在 A1 注册前或 CPU 上调用作判卷基准）。"""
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
