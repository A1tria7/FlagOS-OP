# 注册: 路线 A1（torch 算子替换 · aten 宿主）。
#
# ⚠️ copy_ 是极高频内部算子，注册后进程内所有 copy_ 都走本实现。测试须
# 在注册前取原生参考；示例编排里框架层用子进程隔离。
from __future__ import annotations

import json
import os

import torch

CALL_COUNT = {"copy_": 0}
_COUNT_BASE = os.environ.get("A1_COPY_COUNT_FILE")
COUNT_FILE = f"{_COUNT_BASE}.{os.getpid()}" if _COUNT_BASE else None

_LIB = None


def _bump() -> None:
    CALL_COUNT["copy_"] = CALL_COUNT.get("copy_", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE) as f:
                counts = json.load(f)
        except (OSError, ValueError):
            pass
        counts["copy_"] = counts.get("copy_", 0) + 1
        with open(COUNT_FILE, "w") as f:
            json.dump(counts, f)


_COPY_TRITON_FN = None


def _get_copy_triton():
    global _COPY_TRITON_FN
    if _COPY_TRITON_FN is not None:
        return _COPY_TRITON_FN
    try:
        from .kernel.triton_level import copy_triton
    except ImportError:
        try:
            from ops.copy_.kernel.triton_level import copy_triton
        except ImportError:
            from kernel.triton_level import copy_triton
    _COPY_TRITON_FN = copy_triton
    return _COPY_TRITON_FN


def copy_aten(self, src, non_blocking: bool = False):
    """aten::copy_(Tensor self, Tensor src, bool non_blocking=False) -> Tensor"""
    _bump()
    return _get_copy_triton()(self, src, non_blocking)


# ── 平台选择（cambricon/MLU590 + p800-kunlunxin + ascend910）──
# 按 ops/embedding 范式做多后端 + PLATFORM.md/MERGE.md。
# Dashener2 2026-10-09-fix register_a1 签名升级（issue #19）: counter + platform，
# 默认 dispatch_key 对齐模板（AutogradPrivateUse1）；_DEVICE_PROBE 注册守卫。
# Daizijian258 2026-12-24-fix 新增 ascend910 (Huawei Ascend 910C) 平台绑定与 PrivateUse1 双候选按栈路由。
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
    """注册 copy_ 到 aten；Library 对象必须保持引用（否则被回收）。

    dispatch_key: 默认 AutogradPrivateUse1（对齐模板）；Ascend NPU 上 PyTorch 内置
        VariableType::copy_ 在 Autograd 层维护 CopyBackwards / 叶子节点保护与 _version 自增后
        向 PrivateUse1 分发，故 ascend910 绑定底层 PrivateUse1 可同时覆盖 eager / no_grad /
        inference_mode 与 autograd 全路径。
    counter: 可选 dict，命中计数写入 counter["n"]（op 层拦截验证）。
    platform: 显式平台名（多平台时优先于 dispatch_key 推断）。
    """
    global _LIB
    backend = _backend_for(dispatch_key, platform)
    if not _probe_ok(backend):
        raise RuntimeError(
            f"register_a1 backend={backend!r}, dispatch_key={dispatch_key!r} "
            f"需要可用的 {backend} 设备")
    fn = copy_aten
    if counter is not None:
        def fn(*args, **kwargs):
            counter["n"] = counter.get("n", 0) + 1
            return copy_aten(*args, **kwargs)
    _LIB = torch.library.Library("aten", "IMPL")
    bind_key = "PrivateUse1" if backend == "ascend910" else dispatch_key
    _LIB.impl("copy_", fn, bind_key)
    return _LIB


register = register_a1
