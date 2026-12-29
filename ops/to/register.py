# 注册: 路线 A1（torch 算子替换 · aten 公开算子宿主）。
#
# ⚠️ aten::to 四重载（to.dtype / to.device / to.other / to.dtype_layout）在 PyTorch 中属于
# CompositeImplicitAutograd（无内置 VariableType 包装）:
#   - 仅绑 PrivateUse1 会在 requires_grad 反向传播时触发 VariableFallbackKernel 告警；
#   - 仅绑 AutogradPrivateUse1 会在 torch.inference_mode() 下零命中（known-issues #19.3）；
#   - 因此遵循本库 ops/softmax/register.py 双键范式，同时绑定 AutogradPrivateUse1 + PrivateUse1，
#     并在实现内直调底层 Triton/PyACL 内核（不向 PrivateUse1 二次 redispatch），从而同时实现:
#       1) eager / no_grad / autograd / inference_mode 四模式全命中且单次精确计数；
#       2) copy=False 同属性零拷贝返回 self 本身（完整保留原 autograd 图）；
#       3) 浮点/复数转换建立 _ToAutogradFn 自定义反向传播（零告警），整型/布尔转换自动剥离 grad。
#
# Daizijian258 2026-12-25-fix 新增 Ascend 910C aten::to 四重载双键 A1 注册
# # Daizijian258 <Fighter141@users.noreply.github.com>
from __future__ import annotations

import json
import os
from typing import Optional

import torch

CALL_COUNT = {"to": 0}
_COUNT_BASE = os.environ.get("A1_TO_COUNT_FILE")
COUNT_FILE = f"{_COUNT_BASE}.{os.getpid()}" if _COUNT_BASE else None

_LIB = None
_TO_MOD = None


def _bump() -> None:
    CALL_COUNT["to"] = CALL_COUNT.get("to", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE) as f:
                counts = json.load(f)
        except (OSError, ValueError):
            pass
        counts["to"] = counts.get("to", 0) + 1
        with open(COUNT_FILE, "w") as f:
            json.dump(counts, f)


def _get_to_mod():
    global _TO_MOD
    if _TO_MOD is not None:
        return _TO_MOD
    try:
        from .kernel import triton_level as _m
    except ImportError:
        try:
            from ops.to.kernel import triton_level as _m
        except ImportError:
            from kernel import triton_level as _m
    _TO_MOD = _m
    return _TO_MOD


class _ToAutogradFn(torch.autograd.Function):
    """aten::to 自定义前反向（直调底层 Triton/PyACL 原语，零 ATen 递归、零 VariableFallback 告警）。"""

    @staticmethod
    def forward(ctx, self, tgt_dt, tgt_layout, tgt_dev, pin_memory, non_blocking, memory_format):
        ctx.src_dtype = self.dtype
        ctx.src_device = self.device
        prim_fn = _get_to_mod()._get_to_copy_prim()
        return prim_fn(
            self,
            dtype=tgt_dt,
            layout=tgt_layout,
            device=tgt_dev,
            pin_memory=pin_memory,
            non_blocking=non_blocking,
            memory_format=memory_format,
        )

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None, None, None, None, None, None, None
        if grad_output.device == ctx.src_device and grad_output.dtype == ctx.src_dtype:
            grad_self = grad_output
        else:
            prim_fn = _get_to_mod()._get_to_copy_prim()
            with torch.no_grad():
                grad_self = prim_fn(grad_output, dtype=ctx.src_dtype, device=ctx.src_device)
        return grad_self, None, None, None, None, None, None


def _dispatch_to_core(
    self: torch.Tensor,
    *,
    tgt_dt: torch.dtype,
    tgt_layout: torch.layout,
    tgt_dev: torch.device,
    pin_memory: Optional[bool],
    non_blocking: bool,
    copy: bool,
    memory_format: Optional[torch.memory_format],
) -> torch.Tensor:
    mod = _get_to_mod()
    if mod.can_return_self_alias(
        self,
        tgt_dt=tgt_dt,
        tgt_layout=tgt_layout,
        tgt_dev=tgt_dev,
        pin_memory=pin_memory,
        copy=copy,
        memory_format=memory_format,
    ):
        return self

    if (
        torch.is_grad_enabled()
        and self.requires_grad
        and (tgt_dt.is_floating_point or tgt_dt.is_complex)
    ):
        return _ToAutogradFn.apply(
            self, tgt_dt, tgt_layout, tgt_dev, pin_memory, non_blocking, memory_format
        )

    prim_fn = mod._get_to_copy_prim()
    with torch.no_grad():
        return prim_fn(
            self,
            dtype=tgt_dt,
            layout=tgt_layout,
            device=tgt_dev,
            pin_memory=pin_memory,
            non_blocking=non_blocking,
            memory_format=memory_format,
        )


def to_dtype_aten(self, dtype, non_blocking: bool = False, copy: bool = False, memory_format=None):
    """aten::to.dtype(Tensor(a) self, ScalarType dtype, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None) -> Tensor(a)"""
    _bump()
    return _dispatch_to_core(
        self,
        tgt_dt=dtype,
        tgt_layout=self.layout,
        tgt_dev=self.device,
        pin_memory=None,
        non_blocking=non_blocking,
        copy=copy,
        memory_format=memory_format,
    )


def to_device_aten(
    self, device, dtype, non_blocking: bool = False, copy: bool = False, memory_format=None
):
    """aten::to.device(Tensor(a) self, Device device, ScalarType dtype, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None) -> Tensor(a)"""
    _bump()
    tgt_dev = _get_to_mod().normalize_target_device(self, device)
    return _dispatch_to_core(
        self,
        tgt_dt=(self.dtype if dtype is None else dtype),
        tgt_layout=self.layout,
        tgt_dev=tgt_dev,
        pin_memory=None,
        non_blocking=non_blocking,
        copy=copy,
        memory_format=memory_format,
    )


def to_other_aten(self, other, non_blocking: bool = False, copy: bool = False, memory_format=None):
    """aten::to.other(Tensor(a) self, Tensor other, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None) -> Tensor(a)"""
    _bump()
    return _dispatch_to_core(
        self,
        tgt_dt=other.dtype,
        tgt_layout=self.layout,
        tgt_dev=other.device,
        pin_memory=None,
        non_blocking=non_blocking,
        copy=copy,
        memory_format=memory_format,
    )


def to_dtype_layout_aten(
    self,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    non_blocking: bool = False,
    copy: bool = False,
    memory_format=None,
):
    """aten::to.dtype_layout(Tensor(a) self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, bool non_blocking=False, bool copy=False, MemoryFormat? memory_format=None) -> Tensor(a)"""
    _bump()
    tgt_dev = _get_to_mod().normalize_target_device(self, device)
    return _dispatch_to_core(
        self,
        tgt_dt=(self.dtype if dtype is None else dtype),
        tgt_layout=(self.layout if layout is None else layout),
        tgt_dev=tgt_dev,
        pin_memory=pin_memory,
        non_blocking=non_blocking,
        copy=copy,
        memory_format=memory_format,
    )


_BACKENDS = {"ascend910": "ascend910", "ascend": "ascend910"}


def _probe_ok(backend: str) -> bool:
    if backend == "ascend910":
        try:
            import torch_npu  # noqa: F401
        except Exception:
            return False
        return hasattr(torch, "npu") and torch.npu.is_available()
    return False


def _backend_for(dispatch_key: str, platform=None) -> str:
    if platform is not None:
        if platform not in _BACKENDS:
            raise RuntimeError(f"未知 platform={platform!r}; 已支持: {list(_BACKENDS)}")
        return _BACKENDS[platform]
    if dispatch_key in ("AutogradPrivateUse1", "PrivateUse1"):
        return "ascend910"
    raise RuntimeError(
        f"未知 dispatch_key={dispatch_key!r}; 已支持: ['AutogradPrivateUse1', 'PrivateUse1']"
        "（或显式传 platform='ascend910'）"
    )


def _wrap_counter(fn, counter: dict | None):
    if counter is None:
        return fn

    def wrapped(*args, **kwargs):
        counter["n"] = counter.get("n", 0) + 1
        return fn(*args, **kwargs)

    return wrapped


def register_a1(
    dispatch_key: str = "AutogradPrivateUse1",
    counter: dict | None = None,
    platform=None,
) -> torch.library.Library:
    """双键注册 aten::to 四重载（to.dtype / to.device / to.other / to.dtype_layout）；Library 必须保持引用。"""
    global _LIB
    backend = _backend_for(dispatch_key, platform)
    if not _probe_ok(backend):
        raise RuntimeError(
            f"register_a1 backend={backend!r}, dispatch_key={dispatch_key!r} 需要可用的 {backend} 设备"
        )
    overloads = (
        ("to.dtype", _wrap_counter(to_dtype_aten, counter)),
        ("to.device", _wrap_counter(to_device_aten, counter)),
        ("to.other", _wrap_counter(to_other_aten, counter)),
        ("to.dtype_layout", _wrap_counter(to_dtype_layout_aten, counter)),
    )
    _LIB = torch.library.Library("aten", "IMPL")
    for key in ("AutogradPrivateUse1", "PrivateUse1"):
        for op_overload, fn in overloads:
            _LIB.impl(op_overload, fn, key)
    return _LIB


register = register_a1
