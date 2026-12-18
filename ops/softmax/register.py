# 注册: 路线 A1（torch 算子替换 · aten 宿主）。
#
# softmax 是标准 aten 公开算子，宿主决定交付路径 = A1。
# thead-ppu 算子本地注册 key = **AutogradCUDA**（ops/sdpa/PLATFORM.md §3c
# 先例; known-issues #19.3 inference_mode 零命中为平台边界）。
# issue #55 要求 softmax 与 _softmax 同时验证并记录调用关系——
# 公开 softmax 的注册实现委托原生 ``aten::softmax.int_dtype`` 重载
# （半精度 + dtype 语义经该重载表达）; 原语 _softmax 的独立注册在
# ops/_softmax（二者关系: F.softmax → aten::softmax → _softmax 原语,
# 平台绑定见各自 PLATFORM.md）。
#
# autograd: 委托原生——SoftmaxBackward 原生节点随 redispatch 自动建立。
#
# 调用计数: pid 分片文件（docs/testing.md「pid 分片」）。
from __future__ import annotations

import importlib.util
import json
import os

import torch

CALL_COUNT = {"softmax": 0}
_COUNT_BASE = os.environ.get("A1_SOFTMAX_COUNT_FILE")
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
    CALL_COUNT["softmax"] = CALL_COUNT.get("softmax", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE) as f:
                counts = json.load(f)
        except (OSError, ValueError):
            pass
        counts["softmax"] = counts.get("softmax", 0) + 1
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


class _SoftmaxFn(torch.autograd.Function):
    """原生 forward（CUDA redispatch 下探厂商 kernel）+ 标准解析反向。

    softmax 反向（数学恒等式, 与 ATen SoftmaxBackward 同式）:
        dX = Y ⊙ (g − (Y⊙g).sum(dim, keepdim))
    其中 Y 为前向输出（减 max 稳定归一化的结果, 保存复用避免重算）。
    dtype 参数（half_to_float 语义）反向: g 先 cast 回输入 dtype 口径
    （ATen 语义: 输出 fp32 时梯度先在 fp32 域计算再落回输入 dtype）。
    """

    @staticmethod
    def forward(ctx, self, dim, dtype):
        out = _kfn("softmax")(self, dim, dtype)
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


def softmax_aten(self, dim, dtype=None):
    """aten::softmax(Tensor self, int dim, *, ScalarType? dtype=None)"""
    _bump()
    if torch.is_grad_enabled() and isinstance(self, torch.Tensor) \
            and self.requires_grad:
        return _SoftmaxFn.apply(self, dim, dtype)
    return _kfn("softmax")(self, dim, dtype)


def softmax_direct_aten(self, dim, dtype=None):
    """CUDA **基键**直调 impl（C2 注入专用; 与生产 impl 的区别见
    kernel.softmax_ppu_direct docstring; autocast 覆盖边界与 linear
    基键口径同——仅用于 C2 注入子进程, 生产注册仍 AutogradCUDA）。"""
    _bump()
    return _kfn("softmax_direct")(self, dim, dtype)


def register_a1(dispatch_key: str = "AutogradCUDA",
                counter: dict | None = None,
                platform=None) -> torch.library.Library:
    """注册 softmax 到 aten；Library 必须保持引用（thead 范式:
    AutogradCUDA + 解析反向, 理由同 ops/native_layer_norm/register.py）。"""
    global _LIB, _KERNEL, _PLATFORM
    backend = _backend_for(dispatch_key, platform)
    if not _probe_ok(backend):
        raise RuntimeError(
            f"register_a1 backend={getattr(backend, '__name__', backend)!r}, "
            f"dispatch_key={dispatch_key!r} 需要可用的目标设备")
    _KERNEL, _PLATFORM = backend, backend.PLATFORM
    # 基键 CUDA → 直调 impl（C2 注入口径; 其余键 → 生产 impl）
    base_fn = softmax_direct_aten if dispatch_key == "CUDA" \
        else softmax_aten
    fn = base_fn
    if counter is not None:
        def fn(*args, **kwargs):
            counter["n"] = counter.get("n", 0) + 1
            return base_fn(*args, **kwargs)
    _LIB = torch.library.Library("aten", "IMPL")
    if backend is _ascend:
        for key in ("AutogradPrivateUse1", "PrivateUse1"):
            _LIB.impl("softmax.int", fn, key)
        return _LIB
    # ⚠️ aten::softmax 无 default 重载（本栈重载集 int/Dimname/int_out,
    # 真机实测）——必须按重载名绑定 "softmax.int"（F.softmax 的实际路由
    # 落点）; 按 "softmax" 绑定会注册到无 schema 空壳, 调用永不命中
    # （op 层"未被拦截"实证）。
    _LIB.impl("softmax.int", fn, dispatch_key)
    return _LIB


register = register_a1
