# 注册: 路线 A1（torch 算子替换 · aten 宿主）。
from __future__ import annotations

import json
import os

import torch

CALL_COUNT = {"contiguous": 0}
_COUNT_BASE = os.environ.get("A1_CONTIGUOUS_COUNT_FILE")
COUNT_FILE = f"{_COUNT_BASE}.{os.getpid()}" if _COUNT_BASE else None

_LIB = None


def _bump() -> None:
    CALL_COUNT["contiguous"] = CALL_COUNT.get("contiguous", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE) as f:
                counts = json.load(f)
        except (OSError, ValueError):
            pass
        counts["contiguous"] = counts.get("contiguous", 0) + 1
        with open(COUNT_FILE, "w") as f:
            json.dump(counts, f)


_CONTIGUOUS_TRITON_FN = None


def _get_contiguous_triton():
    global _CONTIGUOUS_TRITON_FN
    if _CONTIGUOUS_TRITON_FN is not None:
        return _CONTIGUOUS_TRITON_FN
    try:
        from .kernel.triton_level import contiguous_triton
    except ImportError:
        try:
            from ops.contiguous.kernel.triton_level import contiguous_triton
        except ImportError:
            from kernel.triton_level import contiguous_triton
    _CONTIGUOUS_TRITON_FN = contiguous_triton
    return _CONTIGUOUS_TRITON_FN


class _ContiguousAutogradFn(torch.autograd.Function):
    """Ascend NPU 双键注册下的 CloneBackward 等价反向（零 ATen 重入、零告警）。"""

    @staticmethod
    def forward(ctx, self, memory_format):
        return _get_contiguous_triton()(self, memory_format)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def contiguous_aten(self, *, memory_format=torch.contiguous_format):
    """aten::contiguous(Tensor self, *, MemoryFormat memory_format=...)"""
    _bump()
    mf = torch.contiguous_format if memory_format is None else memory_format
    if (
        isinstance(self, torch.Tensor)
        and self.device.type == "npu"
        and torch.is_grad_enabled()
        and self.requires_grad
    ):
        if (
            mf == torch.contiguous_format
            and self.layout == torch.strided
            and self.is_contiguous(memory_format=mf)
            and not self.is_neg()
            and not self.is_conj()
        ):
            return self
        return _ContiguousAutogradFn.apply(self, memory_format)
    return _get_contiguous_triton()(self, memory_format)


# ── 平台选择（cambricon/MLU590 + p800-kunlunxin + ascend910）──
# 按 ops/embedding 范式做多后端 + PLATFORM.md/MERGE.md。
# Dashener2 2026-10-09-fix register_a1 签名升级（issue #19）: counter + platform，
# 默认 dispatch_key 对齐模板（AutogradPrivateUse1）；_DEVICE_PROBE 注册守卫。
# # Dashener2 <dashen272@outlook.com>
# Daizijian258 2026-12-25-fix 新增 ascend910 (Huawei Ascend 910C) 平台绑定与 PrivateUse1 双候选按栈路由。
# # Daizijian258 <Fighter141@users.noreply.github.com>
_BACKENDS = {
    "cambricon": "cambricon",
    "p800-kunlunxin": "p800-kunlunxin",
    "ascend910": "ascend910",
    "ascend": "ascend910",
}
_PRIVATEUSE1_BACKEND: str | None = None


def _probe_ok(backend: str) -> bool:
    if backend == "ascend910":
        try:
            import torch_npu  # noqa: F401  触发 torch.npu 注册
        except Exception:
            return False
        return hasattr(torch, "npu") and torch.npu.is_available()
    if backend == "cambricon":
        try:
            import torch_mlu  # noqa: F401  触发 torch.mlu 注册
        except Exception:
            return False
        return hasattr(torch, "mlu") and torch.mlu.is_available()
    if backend == "p800-kunlunxin":
        try:
            import torch_xmlir  # noqa: F401  XPU 经 XMLIR 暴露为 cuda
        except Exception:
            return False
        return torch.cuda.is_available()
    return False


def _privateuse1_backend() -> str:
    """PrivateUse1 / AutogradPrivateUse1 双候选（ascend910 / cambricon）按活跃栈身份路由并缓存。"""
    global _PRIVATEUSE1_BACKEND
    if _PRIVATEUSE1_BACKEND is not None:
        return _PRIVATEUSE1_BACKEND
    if _probe_ok("ascend910"):
        _PRIVATEUSE1_BACKEND = "ascend910"
        return _PRIVATEUSE1_BACKEND
    if _probe_ok("cambricon"):
        _PRIVATEUSE1_BACKEND = "cambricon"
        return _PRIVATEUSE1_BACKEND
    return "cambricon"


def _backend_for(dispatch_key: str, platform=None):
    if platform is not None:
        if platform not in _BACKENDS:
            raise RuntimeError(
                f"未知 platform={platform!r}; 已支持: {list(_BACKENDS)}"
                "（新平台接入见 ops/embedding/PLATFORM.md §5）")
        return _BACKENDS[platform]
    if dispatch_key in ("AutogradPrivateUse1", "PrivateUse1"):
        return _privateuse1_backend()
    by_key = {
        "AutogradCUDA": "p800-kunlunxin",     # P800 canonical A1 key
        "CUDA": "p800-kunlunxin",             # P800 兼容 key
    }
    if dispatch_key not in by_key:
        raise RuntimeError(
            f"未知 dispatch_key={dispatch_key!r}; 已支持: "
            "['AutogradPrivateUse1', 'PrivateUse1', 'AutogradCUDA', 'CUDA']"
            "（或显式传 platform）")
    return by_key[dispatch_key]


def register_a1(dispatch_key: str = "AutogradPrivateUse1",
                counter: dict | None = None,
                platform=None) -> torch.library.Library:
    """注册 contiguous 到 aten；Library 对象必须保持引用（否则被回收）。

    dispatch_key: 默认 AutogradPrivateUse1（对齐模板）；Ascend NPU 上 torch_npu
        在 AutogradPrivateUse1 层建立 CloneBackward0 后向 PrivateUse1 下发，故
        ascend910 绑定底层 PrivateUse1 可同时覆盖 eager / no_grad / inference_mode / autograd。
    counter: 可选 dict，命中计数写入 counter["n"]（op 层拦截验证）。
    platform: 显式平台名（多平台时优先于 dispatch_key 推断）。
    """
    global _LIB
    backend = _backend_for(dispatch_key, platform)
    if not _probe_ok(backend):
        raise RuntimeError(
            f"register_a1 backend={backend!r}, dispatch_key={dispatch_key!r} "
            f"需要可用的 {backend} 设备")
    fn = contiguous_aten
    if counter is not None:
        def fn(*args, **kwargs):
            counter["n"] = counter.get("n", 0) + 1
            return contiguous_aten(*args, **kwargs)
    _LIB = torch.library.Library("aten", "IMPL")
    if backend == "ascend910":
        for key in ("AutogradPrivateUse1", "PrivateUse1"):
            _LIB.impl("contiguous", fn, key)
        return _LIB
    _LIB.impl("contiguous", fn, dispatch_key)
    return _LIB


register = register_a1
