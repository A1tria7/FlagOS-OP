"""Ascend 910 linear backend — 原生组合分解复用（issue #72）。

台账结论（issue #72 序号 9）:
  - ``aten::linear`` 在 torch_npu 2.10.0 / CANN 9.0 原生可用（2D/3D ×
    有/无 bias × fp16/bf16/fp32 + 非连续输入 + 1D 输入; 梯度对齐原生
    组合公式）;
  - 原生长路径是 CompositeImplicitAutograd：硬编码分解为
    ``addmm``（有 bias）/ ``mm``（无 bias）/ ``matmul``（1D weight 或
    末维不匹配），厂商 GEMM kernel 即底层实现；
  - 生产实现按 ATen LinearAlgebra 同式复刻该分解（直接复用厂商 GEMM
    kernel），无同键递归（调用的是 addmm/mm/matmul 不同算子名）;
  - 其他 dtype / 非 NPU 设备由 register 层显式报错（不静默回退）。
"""
from __future__ import annotations

import torch

from common.ascend_dense import PLATFORM, SUPPORTED_DTYPES
from common.ascend_dense import device_is_ascend, has_ascend_stack
from common.ascend_dense import linear as _common_linear

_OP = "linear"


def _has_ascend_stack() -> bool:
    return has_ascend_stack()


def _device_is_ascend(device: torch.device) -> bool:
    return device_is_ascend(device)


def linear_ppu(input: torch.Tensor, weight: torch.Tensor,
               bias: torch.Tensor | None = None) -> torch.Tensor:
    """生产实现: ATen 原生组合分解（复用 torch_npu addmm/mm GEMM）。"""
    return _common_linear(input, weight, bias)


def linear_ppu_direct(input: torch.Tensor, weight: torch.Tensor,
                      bias: torch.Tensor | None = None) -> torch.Tensor:
    """直调口径（C2 注入/同进程全量注册）: 与生产同式, 无 aten::linear
    重入——分解只用 addmm/mm/matmul。"""
    return _common_linear(input, weight, bias)


def _linear_route(input: torch.Tensor, weight: torch.Tensor,
                  bias: torch.Tensor | None = None) -> torch.Tensor:
    """纯语义路由（CPU 单元测试可直调; 与 ATen 分解同式）。"""
    return _common_linear(input, weight, bias)


# 中性别名（register/facade 同式调用）
linear = linear_ppu
