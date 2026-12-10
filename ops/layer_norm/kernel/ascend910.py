"""Ascend 910 layer_norm backend — 组合实现（issue #72 序号 16）。

台账结论:
  - 公开入口 ``aten::layer_norm`` 在 torch_npu 2.10.0 / CANN 9.0 原生
    可用（fp16/bf16/fp32；2D/3D）;
  - 公开入口是 native_layer_norm 的包装（原生统计量 mean/rstd 恒 fp32），
    本实现按同一语义用 ATen 归约组合表达（mean / var / rsqrt），
    fp32 内部计算后 cast 回输入 dtype;
  - 反向委托原生 ``aten::native_layer_norm_backward``（torch_npu 厂商
    kernel，真机可用），与公开入口的原生梯度同式;
  - 与 ops/native_layer_norm 的配对关系、统计量形状边界见 PLATFORM.md。
"""
from __future__ import annotations

import torch

from common.ascend_dense import PLATFORM, SUPPORTED_DTYPES
from common.ascend_dense import device_is_ascend, has_ascend_stack
from common.ascend_dense import layer_norm as _common_layer_norm
from common.ascend_dense import layer_norm_stats as _common_stats

_OP = "layer_norm"


def _has_ascend_stack() -> bool:
    return has_ascend_stack()


def _device_is_ascend(device: torch.device) -> bool:
    return device_is_ascend(device)


def layer_norm_ppu(input: torch.Tensor, normalized_shape, weight, bias,
                   eps: float = 1e-5) -> torch.Tensor:
    return _common_layer_norm(input, normalized_shape, weight, bias, eps)


def layer_norm_ppu_direct(input: torch.Tensor, normalized_shape, weight,
                          bias, eps: float = 1e-5) -> torch.Tensor:
    """直调口径: 与生产同式, 无 aten::layer_norm 重入。"""
    return _common_layer_norm(input, normalized_shape, weight, bias, eps)


def layer_norm_stats_ppu(input: torch.Tensor, normalized_shape, weight, bias,
                         eps: float = 1e-5):
    """返回 (out, mean, rstd)；统计量 fp32（torch_npu 原生同口径）。"""
    return _common_stats(input, normalized_shape, weight, bias, eps)


def layer_norm_backward_ppu(grad_out: torch.Tensor, input: torch.Tensor,
                            normalized_shape, mean: torch.Tensor,
                            rstd: torch.Tensor, weight, bias,
                            masks=(True, True, True)):
    """反向: 委托原生 ``native_layer_norm_backward``（不同算子名, 无递归）。"""
    return torch.ops.aten.native_layer_norm_backward(
        grad_out.contiguous(), input, list(normalized_shape), mean, rstd,
        weight, bias, list(masks))


# 中性别名
layer_norm = layer_norm_ppu
layer_norm_direct = layer_norm_ppu_direct
