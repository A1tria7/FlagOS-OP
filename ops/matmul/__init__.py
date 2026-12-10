"""Multi-platform ``aten::matmul`` implementation package."""
from __future__ import annotations

import importlib


def _pkg_import(name: str):
    return importlib.import_module("ops.matmul." + name)


def __getattr__(name: str):
    if name == "register_a1":
        return _pkg_import("register").register_a1
    if name == "reference":
        return _pkg_import("reference").matmul_reference
    if name == "matmul_ppu":
        return _pkg_import("kernel.thead_ppu").matmul_ppu
    raise AttributeError(f"ops.matmul has no attribute {name!r}")


def matmul_p800(a, b):
    return _pkg_import("kernel.backends.p800_kunlunxin").matmul_p800(a, b)


def matmul_mlu590(a, b):
    return _pkg_import("kernel.backends.mlu590").matmul_mlu(a, b)


def matmul_biren(a, b):
    return _pkg_import("kernel.backends.biren").matmul_biren(a, b)


__all__ = [
    "register_a1", "reference", "matmul_ppu", "matmul_p800",
    "matmul_mlu590", "matmul_biren",
]
