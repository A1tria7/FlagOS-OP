"""Ascend 910 softmax backend — 公开入口组合实现（issue #72 序号 40/41）。

台账结论:
  - 公开入口 ``aten::softmax.int`` 原生可用（fp16/bf16/fp32; dtype 参数、
    任意 dim），底层路由到 ``aten::_softmax``（half_to_float 语义）;
  - 生产实现按原生 SoftMax.cpp 语义表达: dtype=None 半精度输入在 fp32
    域计算后 cast 回输入 dtype；显式 dtype 先在目标 dtype 域计算;
    内部调用 ``aten::_softmax``（不同算子名, 无递归；同进程若注册
    ops._softmax 则落入其实现——族行为, 双入口分别计数）;
  - 与 ops/_softmax 的入口关系与 half_to_float 边界见 PLATFORM.md。
"""
from __future__ import annotations

import torch

from common.ascend_dense import PLATFORM, SUPPORTED_DTYPES
from common.ascend_dense import device_is_ascend, has_ascend_stack
from common.ascend_dense import softmax as _common_softmax

_OP = "softmax"


def _has_ascend_stack() -> bool:
    return has_ascend_stack()


def _device_is_ascend(device: torch.device) -> bool:
    return device_is_ascend(device)


def softmax_ppu(self: torch.Tensor, dim: int = -1,
                dtype: torch.dtype | None = None) -> torch.Tensor:
    return _common_softmax(self, dim, dtype)


def softmax_ppu_direct(self: torch.Tensor, dim: int = -1,
                       dtype: torch.dtype | None = None) -> torch.Tensor:
    """直调口径: 与生产同式, 无 aten::softmax 重入。"""
    return _common_softmax(self, dim, dtype)


# 中性别名
softmax = softmax_ppu
