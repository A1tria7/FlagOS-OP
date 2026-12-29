# _to_copy 语义参考实现——判卷标准，先于 kernel 编写。
#
# 语义 (aten::_to_copy(Tensor self, *, ScalarType? dtype=None, Layout? layout=None,
#       Device? device=None, bool? pin_memory=None, bool non_blocking=False,
#       MemoryFormat? memory_format=None) -> Tensor):
#   - 始终分配独立新存储（不同于公开 aten::to，即使 dtype/device/layout 均不变，
#     numel > 0 时仍返回新存储张量 out is not self）。
#   - memory_format 为 None 或 preserve_format 时：对 non-overlapping 且 dense 的输入
#     保留原始 stride（例如转置 (1, M) 或 4D permute），对非稠密视图（步长切片/expand）
#     输出标准 contiguous 步长；memory_format=contiguous_format 时输出标准连续步长。
#
# Daizijian258 2026-12-25-fix 新增 aten::_to_copy 语义参考实现
# # Daizijian258 <Fighter141@users.noreply.github.com>
from __future__ import annotations

from typing import Optional

import torch


def _to_copy_reference(
    self: torch.Tensor,
    *,
    dtype: Optional[torch.dtype] = None,
    layout: Optional[torch.layout] = None,
    device: Optional[torch.device] = None,
    pin_memory: Optional[bool] = None,
    non_blocking: bool = False,
    memory_format: Optional[torch.memory_format] = None,
) -> torch.Tensor:
    """原生 ``aten::_to_copy.default`` 参考实现（须在 A1 注册前或 CPU 上调用作判卷基准）。"""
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
