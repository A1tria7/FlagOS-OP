"""Ascend 910 softmax backend — 公开入口组合实现（issue #72 序号 40/41）。

台账结论:
  - 公开入口 ``aten::softmax.int`` 原生可用（fp16/bf16/fp32; dtype 参数、
    任意 dim），原生底层路由到 ``aten::_softmax``（half_to_float 语义）;
  - Ascend 生产实现按原生 SoftMax.cpp 语义**直接组合**（max/exp/sum，
    始终 fp32 归约后 cast）：dtype=None 半精度输入在 fp32 域计算后 cast
    回输入 dtype；显式 dtype **先 cast 输入到该 dtype** 再归约（与原生
    先量化一致）。本实现不调用 ``aten::_softmax``，因此单独注册
    ops/_softmax 时公开入口**不会**消费其 Python 注册面（双入口独立
    计数，平台记录见 PLATFORM.md）；
  - 有限标量 softmax 恒 1；NaN/±Inf 标量按浮点传播为 NaN（0 维按长度一
    复用归约，不用 ones_like 特判）；空张量先校验 dim（非法 dim 报越界，
    合法空维返回空张量）；显式输出 dtype 限 fp16/bf16/fp32，int64/bool
    转换前显式拒绝；长维 fp16 由 fp32 归约避免溢出。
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
