# Triton 级实现: aten::to（覆盖 to.dtype / to.device / to.other / to.dtype_layout 四重载）
# 的华为昇腾 Ascend 910C (ascend910) 版本（FlagAKA 生成并真机审计晋升）。
#
# 核心设计:
#   1. 精确实现 ATen to_impl 别名零拷贝快路径: 当 copy=False 且目标 dtype/device/layout/pin_memory
#      与 memory_format 约束均已满足时，直接返回 self 本身（保留原存储指针与 autograd 图）。
#   2. 需要分配并执行类型转换/布局重排/跨设备传输时，直调同源 FlagAKA 多路径 Triton + PyACL 内核
#      （_to_copy_ascend910 函数级直调，绝不经 ATen Tensor.to / copy_ / contiguous 递归重入）。
#
# Daizijian258 2026-12-25-fix 新增 Ascend 910C aten::to Triton 实现（FlagAKA 生成）
# # Daizijian258 <Fighter141@users.noreply.github.com>
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Optional

import torch

from flag_gems.runtime import torch_device_fn

PLATFORM = "ascend910"
SUPPORTED_DEVICE_TYPES = ("npu",)
_HAS_ASCEND_STACK: Optional[bool] = None
_PRIM_MOD = None


def _has_ascend_stack() -> bool:
    global _HAS_ASCEND_STACK
    if _HAS_ASCEND_STACK is None:
        if importlib.util.find_spec("torch_npu") is None:
            _HAS_ASCEND_STACK = False
        else:
            try:
                import torch_npu  # noqa: F401

                _HAS_ASCEND_STACK = bool(hasattr(torch, "npu") and torch.npu.is_available())
            except Exception:
                _HAS_ASCEND_STACK = False
    return _HAS_ASCEND_STACK


def _get_to_copy_prim():
    """加载同源 FlagAKA _to_copy_ascend910 内核（包态优先，相对路径兜底，跨算子零 ATen 重入）。"""
    global _PRIM_MOD
    if _PRIM_MOD is not None:
        return _PRIM_MOD
    try:
        from ops._to_copy.kernel.triton_level import _to_copy_ascend910

        _PRIM_MOD = _to_copy_ascend910
        return _PRIM_MOD
    except ImportError:
        p = Path(__file__).resolve().parents[2] / "_to_copy" / "kernel" / "triton_level.py"
        spec = importlib.util.spec_from_file_location("ops__to_copy_kernel_triton_level", p)
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        _PRIM_MOD = mod._to_copy_ascend910
        return _PRIM_MOD


def normalize_target_device(self: torch.Tensor, device: Optional[torch.device]) -> torch.device:
    if device is None:
        return self.device
    d = torch.device(device)
    if d.type == "npu" and d.index is None:
        cur = torch_device_fn.current_device() if hasattr(torch_device_fn, "current_device") else 0
        return torch.device("npu", cur)
    return d


def can_return_self_alias(
    self: torch.Tensor,
    *,
    tgt_dt: torch.dtype,
    tgt_layout: torch.layout,
    tgt_dev: torch.device,
    pin_memory: Optional[bool],
    copy: bool,
    memory_format: Optional[torch.memory_format],
) -> bool:
    """判定 aten::to 是否命中零拷贝返回 self 快路径（严格对齐 PyTorch ATen to_impl 契约）。"""
    if tgt_dev.type == "npu" and memory_format not in (
        None,
        torch.preserve_format,
        torch.contiguous_format,
    ):
        raise RuntimeError("Only contiguous_format or preserve_format is supported.")
    if copy:
        return False
    if tgt_dt != self.dtype or tgt_dev != self.device or tgt_layout != self.layout:
        return False
    if pin_memory and not self.is_pinned():
        return False
    if memory_format is None or memory_format == torch.preserve_format:
        return True
    return bool(self.is_contiguous(memory_format=memory_format))


def to_ascend910(
    self: torch.Tensor,
    *,
    dtype: Optional[torch.dtype] = None,
    layout: Optional[torch.layout] = None,
    device: Optional[torch.device] = None,
    pin_memory: Optional[bool] = None,
    non_blocking: bool = False,
    copy: bool = False,
    memory_format: Optional[torch.memory_format] = None,
    other: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Triton + PyACL ``aten::to`` for Huawei Ascend 910C."""
    if not isinstance(self, torch.Tensor):
        raise TypeError(f"to() expects a Tensor, got {type(self)}")
    if other is not None:
        if not isinstance(other, torch.Tensor):
            raise TypeError(f"to.other expects a Tensor `other`, got {type(other)}")
        tgt_dt = other.dtype
        tgt_dev = other.device
        tgt_layout = self.layout
        pin = None
    else:
        tgt_dt = self.dtype if dtype is None else dtype
        tgt_dev = normalize_target_device(self, device)
        tgt_layout = self.layout if layout is None else layout
        pin = pin_memory

    if can_return_self_alias(
        self,
        tgt_dt=tgt_dt,
        tgt_layout=tgt_layout,
        tgt_dev=tgt_dev,
        pin_memory=pin,
        copy=copy,
        memory_format=memory_format,
    ):
        return self

    prim_fn = _get_to_copy_prim()
    return prim_fn(
        self,
        dtype=tgt_dt,
        layout=tgt_layout,
        device=tgt_dev,
        pin_memory=pin,
        non_blocking=non_blocking,
        memory_format=memory_format,
    )


to_triton = to_ascend910
_DEVICE_PROBE = ("npu", (lambda: __import__("torch") and hasattr(torch, "npu") and torch.npu.is_available()))
