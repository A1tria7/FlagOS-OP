"""Ascend 910 native_layer_norm backend — 组合实现 + 原生反向（issue #72 序号 17）。

台账结论:
  - 底层入口 ``aten::native_layer_norm`` 原生可用，三元组
    (out, mean, rstd) 中 out 为输入 dtype、mean/rstd 恒 fp32（真机核对）;
  - 生产实现用 ATen 归约组合计算 fp32 统计量（mean / var / rsqrt），
    与原生统计量语义一致；不调用同名 aten::native_layer_norm，无递归;
  - 反向委托原生 ``aten::native_layer_norm_backward``（不同算子名）。
"""
from __future__ import annotations

import torch

from common.ascend_dense import PLATFORM, SUPPORTED_DTYPES
from common.ascend_dense import device_is_ascend, has_ascend_stack
from common.ascend_dense import native_layer_norm as _common_nln
from common.ascend_dense import layer_norm_stats as _common_stats

_OP = "native_layer_norm"


def _has_ascend_stack() -> bool:
    return has_ascend_stack()


def _device_is_ascend(device: torch.device) -> bool:
    return device_is_ascend(device)


def native_layer_norm_ppu(input: torch.Tensor, normalized_shape, weight,
                          bias, eps: float = 1e-5):
    return _common_nln(input, normalized_shape, weight, bias, eps)


def native_layer_norm_ppu_direct_out(input: torch.Tensor, normalized_shape,
                                     weight, bias, eps: float,
                                     out0: torch.Tensor, out1: torch.Tensor,
                                     out2: torch.Tensor):
    out, mean, rstd = _common_nln(
        input, normalized_shape, weight, bias, eps)
    out0.copy_(out)
    out1.copy_(mean)
    out2.copy_(rstd)
    return out0, out1, out2


def native_layer_norm_backward_ppu(grad_out: torch.Tensor, input: torch.Tensor,
                                   normalized_shape, mean: torch.Tensor,
                                   rstd: torch.Tensor, weight, bias,
                                   masks=(True, True, True)):
    """反向: 委托原生 ``native_layer_norm_backward``（真机可用）。"""
    return torch.ops.aten.native_layer_norm_backward(
        grad_out.contiguous(), input, list(normalized_shape), mean, rstd,
        weight, bias, list(masks))


# 中性别名
native_layer_norm = native_layer_norm_ppu
