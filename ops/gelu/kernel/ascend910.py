"""Ascend 910 gelu backend — 复用 FlagGems CANN pow 修复（issue #72 序号 20）。

台账结论（issue #72「复用组织已有的 CANN 修复」）:
  - 根因（FlagGems issue #5867）: CANN libdevice ``pow`` 查表只有
    float/float 组合，Triton 里 ``pow(x, 2)`` 的整型字面量指数被定型为
    int32 → ``(fp32, int32)`` KeyError，gelu(tanh) 全 dtype 编译失败;
  - 组织修复（FLAG-OP/geluFIX @ f07f222，两层）:
      1) gelu.patch: 指数写 ``2.0``（float），gelu/geglu/gelu_and_mul
         共 8 处同病一起修;
      2) libdevice_pow_promotion.patch: pow 分发器本体把 int 指数提升为
         float（泛用层）。
  - 本机 FlagGems 5.3.5 已含 wt-2026-09-10-fix 的 gelu 修复
    （``pow(x_fp32, 2.0)``），直接复用其实现；
  - 探针同时回放整数指数反例（独立 Triton kernel, 预期
    CompilationError KeyError (fp32,int32)），并验收 none/tanh
    前向+反向（fp16/bf16/fp32）;
  - flag_gems 缺席环境退化为等价的 float 指数 torch 组合（同样不含
    整型指数 pow 写法）。
"""
from __future__ import annotations

import torch

from common.ascend_dense import PLATFORM, SUPPORTED_DTYPES
from common.ascend_dense import device_is_ascend, has_ascend_stack
from common.ascend_dense import gelu as _common_gelu
from common.ascend_dense import gelu_backward as _common_gelu_backward
from common.ascend_dense import gelu_torch as _common_gelu_torch
from common.ascend_dense import gelu_backward_torch as _common_gelu_bwd_torch

_OP = "gelu"


def _has_ascend_stack() -> bool:
    return has_ascend_stack()


def _device_is_ascend(device: torch.device) -> bool:
    return device_is_ascend(device)


def gelu_ppu(self: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    return _common_gelu(self, approximate)


def gelu_backward_ppu(grad: torch.Tensor, self: torch.Tensor,
                      approximate: str = "none") -> torch.Tensor:
    return _common_gelu_backward(grad, self, approximate)


def gelu_triton(self: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    """kernel 层入口（与 thead triton_level.gelu_triton 同签名）。"""
    return _common_gelu(self, approximate)


def gelu_backward_triton(grad: torch.Tensor, self: torch.Tensor,
                         approximate: str = "none") -> torch.Tensor:
    return _common_gelu_backward(grad, self, approximate)


def gelu_torch(self: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    return _common_gelu_torch(self, approximate)


def gelu_backward_torch(grad: torch.Tensor, self: torch.Tensor,
                        approximate: str = "none") -> torch.Tensor:
    return _common_gelu_bwd_torch(grad, self, approximate)


def gelu_native(self: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    """原生对照（kernel 层计时用；注册后不可在 impl 内调用）。"""
    return torch.nn.functional.gelu(self, approximate=approximate)


# 中性别名
gelu = gelu_ppu
