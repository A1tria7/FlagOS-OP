"""ops._to_copy — aten::_to_copy 私有拷贝/类型转换原语算子包。

与 ops.to 的关系:
  - 公开 API 入口 Tensor.to(...) 在未单独注册 ops.to（或跨设备 CPU->NPU 经
    CompositeImplicitAutograd 分解）时，底层落点均为 aten::_to_copy（本目录）；
  - ops.to 与 ops._to_copy 同时注册时，二者均直调纯 Triton + PyACL 内核，
    互不递归调用，按各自职责独立归因计数。

Daizijian258 2026-12-25-fix 新增 Ascend 910C aten::_to_copy 算子包（FlagAKA 生成）
# Daizijian258 <Fighter141@users.noreply.github.com>
"""
from __future__ import annotations

import importlib

PLATFORM = "ascend910"


def _pkg_import(name: str):
    return importlib.import_module("ops._to_copy." + name)


def __getattr__(name: str):
    if name in ("register_a1", "register"):
        return _pkg_import("register").register_a1
    if name == "reference":
        return _pkg_import("reference")._to_copy_reference
    raise AttributeError(f"ops._to_copy has no attribute {name!r}")


__all__ = ["PLATFORM", "register_a1", "register", "reference"]
