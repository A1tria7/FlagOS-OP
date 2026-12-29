# 注册: 路线 A1（torch 算子替换 · aten 私有原语宿主）。
#
# ⚠️ _to_copy 是 Tensor.to(...) 在同设备转换与跨设备 H2D/D2H 下的底层原语：
#   - BackendSelect 在 CPU->NPU (_to_copy(cpu_tensor, device="npu:0")) 时直接路由至 PrivateUse1；
#   - AutogradPrivateUse1 由 PyTorch 内置 VariableType::ToCopyBackward0 接管后下发 PrivateUse1；
#   - 因此绑定 PrivateUse1 即可同时覆盖 eager / no_grad / inference_mode / autograd 与跨设备 H2D/D2H。
#
# Daizijian258 2026-12-25-fix 新增 Ascend 910C aten::_to_copy A1 注册
# # Daizijian258 <Fighter141@users.noreply.github.com>
from __future__ import annotations

import json
import os

import torch

CALL_COUNT = {"_to_copy": 0}
_COUNT_BASE = os.environ.get("A1_TO_COPY_PRIVATE_COUNT_FILE")
COUNT_FILE = f"{_COUNT_BASE}.{os.getpid()}" if _COUNT_BASE else None

_LIB = None
_TO_COPY_FNS = None


def _bump() -> None:
    CALL_COUNT["_to_copy"] = CALL_COUNT.get("_to_copy", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE) as f:
                counts = json.load(f)
        except (OSError, ValueError):
            pass
        counts["_to_copy"] = counts.get("_to_copy", 0) + 1
        with open(COUNT_FILE, "w") as f:
            json.dump(counts, f)


def _get_triton_fns():
    global _TO_COPY_FNS
    if _TO_COPY_FNS is not None:
        return _TO_COPY_FNS
    try:
        from .kernel.triton_level import _to_copy_out_triton, _to_copy_triton
    except ImportError:
        try:
            from ops._to_copy.kernel.triton_level import _to_copy_out_triton, _to_copy_triton
        except ImportError:
            from kernel.triton_level import _to_copy_out_triton, _to_copy_triton
    _TO_COPY_FNS = (_to_copy_triton, _to_copy_out_triton)
    return _TO_COPY_FNS


def _to_copy_aten(
    self,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    non_blocking: bool = False,
    memory_format=None,
):
    """aten::_to_copy(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, bool non_blocking=False, MemoryFormat? memory_format=None) -> Tensor"""
    _bump()
    fn, _ = _get_triton_fns()
    return fn(
        self,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        non_blocking=non_blocking,
        memory_format=memory_format,
    )


def _to_copy_out_aten(self, *, non_blocking: bool = False, memory_format=None, out):
    """aten::_to_copy.out(Tensor self, *, bool non_blocking=False, MemoryFormat? memory_format=None, Tensor(a!) out) -> Tensor(a!)"""
    _bump()
    _, out_fn = _get_triton_fns()
    return out_fn(self, non_blocking=non_blocking, memory_format=memory_format, out=out)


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


def register_a1(
    dispatch_key: str = "AutogradPrivateUse1",
    counter: dict | None = None,
    platform=None,
) -> torch.library.Library:
    """注册 _to_copy 与 _to_copy.out 到 aten；Library 对象必须保持引用。"""
    global _LIB
    backend = _backend_for(dispatch_key, platform)
    if not _probe_ok(backend):
        raise RuntimeError(
            f"register_a1 backend={backend!r}, dispatch_key={dispatch_key!r} 需要可用的 {backend} 设备"
        )
    fn_default = _to_copy_aten
    fn_out = _to_copy_out_aten
    if counter is not None:
        def fn_default(*args, **kwargs):
            counter["n"] = counter.get("n", 0) + 1
            return _to_copy_aten(*args, **kwargs)

        def fn_out(*args, **kwargs):
            counter["n"] = counter.get("n", 0) + 1
            return _to_copy_out_aten(*args, **kwargs)

    _LIB = torch.library.Library("aten", "IMPL")
    _LIB.impl("_to_copy", fn_default, "PrivateUse1")
    _LIB.impl("_to_copy.out", fn_out, "PrivateUse1")
    return _LIB


register = register_a1
