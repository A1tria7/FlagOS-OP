"""Ascend 910 matmul backend — 分形态原生组合复用（issue #72 序号 32）。

台账结论:
  - ``aten::matmul`` 在 torch_npu 2.10.0 / CANN 9.0 原生可用（2D/3D 与
    广播批维、1D 折叠、fp16/bf16/fp32）;
  - 原生 matmul 是组合算子：按形态分发到 dot / mv / mm / bmm，厂商
    GEMM kernel 即底层实现;
  - 生产实现复刻同一分形态路由（直接复用厂商 mm/bmm），无 aten::matmul
    同键递归;
  - 覆盖矩阵乘（2D×2D）与批次广播（ND×ND / 2D×ND / ND×2D）;
    matmul 的实际分发路径与 mm/bmm 直接测试在探针中分别记录。
"""
from __future__ import annotations

import torch

from common.ascend_dense import PLATFORM, SUPPORTED_DTYPES
from common.ascend_dense import device_is_ascend, has_ascend_stack
from common.ascend_dense import matmul as _common_matmul

_OP = "matmul"


def _has_ascend_stack() -> bool:
    return has_ascend_stack()


def _device_is_ascend(device: torch.device) -> bool:
    return device_is_ascend(device)


def matmul_ppu(self: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    return _common_matmul(self, other)


def matmul_ppu_direct(self: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """直调口径: 与生产同式（dot/mv/mm/bmm 组合, 无 matmul 重入）。"""
    return _common_matmul(self, other)


def _matmul_route(tensor1: torch.Tensor, tensor2: torch.Tensor) -> torch.Tensor:
    """纯语义路由（与 ATen matmul 分形态同式）。"""
    return _common_matmul(tensor1, tensor2)


def _should_fold(tensor1: torch.Tensor, tensor2: torch.Tensor) -> bool:
    return tensor1.dim() == 1 or tensor2.dim() == 1 or (
        tensor1.dim() > 2 or tensor2.dim() > 2)


# 中性别名（register/facade 同式调用）
matmul = matmul_ppu
