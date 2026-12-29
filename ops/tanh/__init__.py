"""``ops.tanh`` — ``aten::tanh`` A1 算子包。"""
from __future__ import annotations

import importlib

# wt-2026-12-13-fix
# wt <liyanze1560495@hotmail.com>

PLATFORM = "flaggems-triton"


def _pkg_import(name: str):
    return importlib.import_module("ops.tanh." + name)


def __getattr__(name: str):
    if name == "register_a1":
        return _pkg_import("register").register_a1
    if name == "reference":
        return _pkg_import("reference").tanh_reference
    if name in ("tanh_triton", "tanh_flaggems"):
        return getattr(_pkg_import("kernel.triton_level"), name)
    if name == "tanh_backward_flaggems":
        return _pkg_import("kernel.triton_level").tanh_backward_flaggems
    raise AttributeError(f"ops.tanh has no attribute {name!r}")


__all__ = [
    "PLATFORM", "register_a1", "reference", "tanh_triton",
    "tanh_flaggems", "tanh_backward_flaggems",
]
