# 注册: 路线 A1（torch 算子替换 · aten 私有原语宿主）。
#
# _softmax 是 softmax 的私有原语（公开 API 的内部落点）。
# thead-ppu 注册 key = **基键 CUDA**（与 ops/softmax 同分层口径: 委托型
# 注册在 autograd 节点之下, 原生 backward 保留、inference_mode 拦截;
# scripts/smoke_dispatch_key.py 三口径 7/7 实测）。
#
# 与公开 softmax 的注册边界（issue #55 要求记录）:
#   - ops/softmax 注册 aten::softmax（公开 API 面）;
#   - 本目录注册 aten::_softmax（原语面）——两注册互不遮蔽（不同算子名）;
#   - 公开调用链: F.softmax → aten::softmax（ops/softmax 实现）→ 内部
#     原生落点 aten::_softmax（本实现, 委托原生）。钉选/计数按两个注册
#     分别归因, 不混算。
#
# autograd: 委托原生——SoftmaxBackward 原生节点随基键注册自动保留。
from __future__ import annotations

import importlib.util
import json
import os

import torch

CALL_COUNT = {"_softmax": 0}
_COUNT_BASE = os.environ.get("A1_SOFTMAX_PRIVATE_COUNT_FILE")
COUNT_FILE = f"{_COUNT_BASE}.{os.getpid()}" if _COUNT_BASE else None

_LIB = None
_KERNEL = None
_PLATFORM = None


def _kernel():
    if _KERNEL is not None:
        return _KERNEL
    try:
        from .kernel import thead_ppu as _m
    except ImportError:
        from kernel import thead_ppu as _m
    return _m


def _kfn(name):
    mod = _kernel()
    candidates = [name, f"{name}_ppu"]
    if "_direct" in name:
        candidates.append(name.replace("_direct", "_ppu_direct", 1))
        candidates.append(name.replace("_direct", "_p800_direct", 1))
    for candidate in candidates:
        fn = getattr(mod, candidate, None)
        if fn is not None:
            return fn
    raise AttributeError(f"{mod.__name__} 未提供 {candidates}")


try:
    from .kernel import ascend910 as _ascend
    from .kernel import p800_kunlunxin as _p800
    from .kernel import thead_ppu as _thead
except ImportError:
    from kernel import ascend910 as _ascend
    from kernel import p800_kunlunxin as _p800
    from kernel import thead_ppu as _thead


def _bump() -> None:
    CALL_COUNT["_softmax"] = CALL_COUNT.get("_softmax", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE) as f:
                counts = json.load(f)
        except (OSError, ValueError):
            pass
        counts["_softmax"] = counts.get("_softmax", 0) + 1
        with open(COUNT_FILE, "w") as f:
            json.dump(counts, f)


_BACKENDS = {"thead-ppu": _thead, "ascend910": _ascend,
             "p800-kunlunxin": _p800}


# AutogradCUDA/CUDA 双候选（XMLIR 伪装 CUDA / PPU CUDA 兼容层）进程级缓存——
# 栈身份进程内不变（T1 教训: 无缓存的 find_spec 路由 80-100µs/调用）。
_CUDA_IMPL = None


def _cuda_backend():
    global _CUDA_IMPL
    if _CUDA_IMPL is not None:
        return _CUDA_IMPL
    if importlib.util.find_spec("torch_xmlir") is not None:
        try:
            import torch_xmlir  # noqa: F401

            _CUDA_IMPL = _p800
            return _CUDA_IMPL
        except Exception:
            pass
    if _thead._has_ppu_stack():
        _CUDA_IMPL = _thead
        return _CUDA_IMPL
    raise RuntimeError(
        "AutogradCUDA/CUDA 需要 torch_xmlir（P800）或 PPU 栈（thead），"
        "当前环境两者皆无（或显式传 platform=）")


def _backend_for(dispatch_key: str | None, platform=None):
    if platform is not None:
        if platform not in _BACKENDS:
            raise RuntimeError(
                f"未知 platform={platform!r}; 已支持: {list(_BACKENDS)}")
        return _BACKENDS[platform]
    if dispatch_key in ("AutogradCUDA", "CUDA"):
        return _cuda_backend()
    if dispatch_key in ("AutogradPrivateUse1", "PrivateUse1"):
        return _ascend
    raise RuntimeError(
        f"未知 dispatch_key={dispatch_key!r}; 已支持: AutogradCUDA/CUDA/"
        "AutogradPrivateUse1/PrivateUse1（或显式传 platform）")


def _probe_ok(backend) -> bool:
    if backend is _ascend:
        return _ascend._has_ascend_stack()
    if not torch.cuda.is_available():
        return False
    if backend is _p800:
        return _p800._has_kunlunxin_stack()
    try:
        return any(
            "PPU" in torch.cuda.get_device_name(i)
            for i in range(torch.cuda.device_count())
        )
    except Exception:
        return False


class _SoftmaxPrimFn(torch.autograd.Function):
    """原生 forward（CUDA redispatch）+ 标准解析反向（输出保存复用）。

    dX = Y ⊙ (g − (Y⊙g).sum(dim, keepdim)); h2f=True 时输出 fp32,
    梯度在 fp32 域计算后落回输入 dtype（ATen 语义）。"""

    @staticmethod
    def forward(ctx, self, dim, half_to_float):
        out = _kfn("_softmax")(self, dim, half_to_float)
        ctx.dim = dim
        ctx.self_dtype = self.dtype
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, g):
        (out,) = ctx.saved_tensors
        with torch.no_grad():
            inner = (out * g).sum(dim=ctx.dim, keepdim=True)
            grad_self = out * (g - inner)
            if grad_self.dtype != ctx.self_dtype:
                grad_self = grad_self.to(ctx.self_dtype)
        return grad_self, None, None


def _softmax_aten(self, dim, half_to_float=False):
    """aten::_softmax(Tensor self, int dim, bool half_to_float=False)"""
    _bump()
    if torch.is_grad_enabled() and isinstance(self, torch.Tensor) \
            and self.requires_grad:
        return _SoftmaxPrimFn.apply(self, dim, half_to_float)
    return _kfn("_softmax")(self, dim, half_to_float)


def _softmax_direct_aten(self, dim, half_to_float, out):
    """CUDA **基键**直调 impl——``_softmax.out`` 重载形态（C2 注入专用;
    绑定与回环规避口径见 kernel._softmax_ppu_direct_out docstring;
    autocast 覆盖边界与 linear 基键口径同——仅用于 C2 注入子进程,
    生产注册仍 AutogradCUDA）。"""
    _bump()
    return _kfn("_softmax_direct_out")(
        self, dim, half_to_float, out)


def register_a1(dispatch_key: str = "AutogradCUDA",
                counter: dict | None = None,
                platform=None) -> torch.library.Library:
    """注册 _softmax 到 aten；Library 必须保持引用。"""
    global _LIB, _KERNEL, _PLATFORM
    backend = _backend_for(dispatch_key, platform)
    if not _probe_ok(backend):
        raise RuntimeError(
            f"register_a1 backend={getattr(backend, '__name__', backend)!r}, "
            f"dispatch_key={dispatch_key!r} 需要可用的目标设备")
    _KERNEL, _PLATFORM = backend, backend.PLATFORM
    # 基键 CUDA → 直调 impl（C2 注入口径; 其余键 → 生产 impl）
    base_fn = _softmax_direct_aten if dispatch_key == "CUDA" \
        else _softmax_aten
    fn = base_fn
    if counter is not None:
        def fn(*args, **kwargs):
            counter["n"] = counter.get("n", 0) + 1
            return base_fn(*args, **kwargs)
    _LIB = torch.library.Library("aten", "IMPL")
    if backend is _ascend:
        for key in ("AutogradPrivateUse1", "PrivateUse1"):
            _LIB.impl("_softmax", fn, key)
        return _LIB
    # ⚠️ 基键（C2 注入）只绑 ``_softmax.out`` 重载（native_layer_norm.out
    # 同款口径）: ``.default`` 无法经 Library.impl 单独绑定, 裸名绑定又
    # 会连 ``.default`` 一并拦截致回环——故 ``.default`` 保持原生消费,
    # 成对计数经 ops.softmax 直调显式走 ``.out``。生产（AutogradCUDA）
    # 保持历史裸名绑定不变。
    overload = "_softmax.out" if dispatch_key == "CUDA" else "_softmax"
    _LIB.impl(overload, fn, dispatch_key)
    return _LIB


register = register_a1
