"""ops.to — aten::to 公开类型/设备/布局转换算子包（覆盖 to.dtype / to.device / to.other / to.dtype_layout 四重载）。

与 ops._to_copy 的关系:
  - ops.to 负责公开 API 面（Tensor.to / .float() / .half() / .bfloat16() / nn.Module.to）：
    执行 copy=False 零拷贝别名快路径判定、双键（AutogradPrivateUse1 + PrivateUse1）拦截与自定义反向传播；
  - 需要实际分配并执行拷贝/类型转换/跨设备 D2H 时，直调同源 FlagAKA Triton + PyACL 内核（不经 ATen 重入），
    与 ops._to_copy / ops.copy_ / ops.contiguous 四算子同进程零递归共存；
  - 当源张量位于 CPU（cpu_tensor.to("npu:0")）时，ATen 按源张量 CPU 分发键走 CompositeImplicitAutograd
    分解至 aten::_to_copy，由 BackendSelect 路由至 ops._to_copy@PrivateUse1（职责边界见 PLATFORM.md）。

Daizijian258 2026-12-25-fix 新增 Ascend 910C aten::to 算子包（FlagAKA 生成）
# Daizijian258 <Fighter141@users.noreply.github.com>
"""
from __future__ import annotations

import importlib

PLATFORM = "ascend910"


def _pkg_import(name: str):
    return importlib.import_module("ops.to." + name)


def __getattr__(name: str):
    if name in ("register_a1", "register"):
        return _pkg_import("register").register_a1
    if name == "reference":
        return _pkg_import("reference").to_reference
    raise AttributeError(f"ops.to has no attribute {name!r}")


__all__ = ["PLATFORM", "register_a1", "register", "reference"]
