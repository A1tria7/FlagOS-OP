"""Ascend 910 _softmax 原语 backend（issue #72 序号 41）。

- ``aten::_softmax`` 原生可用；half_to_float=True 且 Half 输入时输出 fp32;
  有限标量恒 1、NaN/±Inf 标量为 NaN（0 维按长度一复用归约）；
- 生产实现用 fp32 域 max/exp/sum 组合表达（不同算子名, 无递归）;
- Ascend 公开入口 ``aten::softmax.int`` 的实现是独立组合，**不调用**
  本原语；单独注册本原语时公开入口不消费该 Python 注册面（与原生
  内部落点不同，平台记录见 ops/softmax/PLATFORM.md）。
"""
from __future__ import annotations

import torch

from common.ascend_dense import PLATFORM, SUPPORTED_DTYPES
from common.ascend_dense import device_is_ascend, has_ascend_stack
from common.ascend_dense import softmax_private as _common_softmax_private

_OP = "_softmax"


def _has_ascend_stack() -> bool:
    return has_ascend_stack()


def _device_is_ascend(device: torch.device) -> bool:
    return device_is_ascend(device)


def _softmax_ppu(self: torch.Tensor, dim: int = -1,
                 half_to_float: bool = False) -> torch.Tensor:
    return _common_softmax_private(self, dim, half_to_float)


def _softmax_ppu_direct_out(self: torch.Tensor, dim: int,
                            half_to_float: bool, *,
                            out: torch.Tensor) -> torch.Tensor:
    out.copy_(_common_softmax_private(self, dim, half_to_float))
    return out


# 中性别名
_softmax = _softmax_ppu
