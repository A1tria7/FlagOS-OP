# 注册: 路线 A1（torch 算子替换 · aten 宿主）。
#
# native_layer_norm 是标准 aten 私有原语（公开 layer_norm 的底层），
# 宿主决定交付路径 = A1。thead-ppu 注册 key = **AutogradCUDA**
# （ops/sdpa/PLATFORM.md §3c thead 范式; known-issues #19.3
# inference_mode 零命中为平台边界, 如实登记）。
#
# ⚠️ 为什么不用基键 CUDA（真机实证 2026-11-25, probes 同源取证）:
#   1) CUDA 键注册会**覆盖**该栈挂在 CUDA 键上的 autocast 粘合
#      （autocast_mode.cpp:169 同键, 覆盖告警实证）→ autograd 断链;
#   2) CUDA 键注册后, CUDA 键 redispatch 重入自身（RecursionError）,
#      CompositeExplicitAutograd 落到组合分解、半精度数值分化
#      （bf16 LN 差 0.031）→ 委托只能下探 AutogradCUDA 之下的厂商
#      kernel。故按仓库 thead 范式: AutogradCUDA 注册 + 自带反向
#      （native_layer_norm_backward 原生委托, 真机可用）。
#
# issue #55 要求 layer_norm 与 native_layer_norm **同时验证**——
# 两目录的注册/测试一一对应（配对关系见各自 README）。
#
# 调用计数: pid 分片文件（docs/testing.md「pid 分片」）。
from __future__ import annotations

import importlib.util
import json
import os

import torch

CALL_COUNT = {"native_layer_norm": 0}
_COUNT_BASE = os.environ.get("A1_NATIVE_LAYER_NORM_COUNT_FILE")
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
    CALL_COUNT["native_layer_norm"] = CALL_COUNT.get("native_layer_norm", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE) as f:
                counts = json.load(f)
        except (OSError, ValueError):
            pass
        counts["native_layer_norm"] = counts.get("native_layer_norm", 0) + 1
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


class _NativeLayerNormFn(torch.autograd.Function):
    """原生 forward（CUDA redispatch）+ 原生 backward 委托。

    mean/rstd 为 fp32 统计量（真机平台口径: PPU 原生 mean/rstd 恒 fp32,
    keepdim 形状——backward 原语按原样消费）。
    """

    @staticmethod
    def forward(ctx, input, normalized_shape, weight, bias, eps):
        out, mean, rstd = _kfn("native_layer_norm")(
            input, normalized_shape, weight, bias, eps)
        ctx.normalized_shape = list(normalized_shape)
        ctx.eps = eps
        ctx.save_for_backward(input, mean, rstd, weight, bias)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        input, mean, rstd, weight, bias = ctx.saved_tensors
        need_w = weight is not None and ctx.needs_input_grad[2]
        need_b = bias is not None and ctx.needs_input_grad[3]
        gi, gw, gb = _kfn("native_layer_norm_backward")(
            grad_out.contiguous(), input, ctx.normalized_shape,
            mean, rstd, weight, bias, (True, need_w, need_b))
        return (gi, None,
                gw if need_w else None,
                gb if need_b else None,
                None)


def native_layer_norm_aten(input, normalized_shape, weight, bias, eps):
    """aten::native_layer_norm(Tensor input, SymInt[] normalized_shape,
    Tensor? weight, Tensor? bias, float eps) -> (Tensor, Tensor, Tensor)"""
    _bump()
    if torch.is_grad_enabled() and isinstance(input, torch.Tensor) \
            and (input.requires_grad
                 or (weight is not None and weight.requires_grad)
                 or (bias is not None and bias.requires_grad)):
        # 三返回值语义: mean/rstd 也需可微暴露——Function 只回 out,
        # mean/rstd 以无梯度张量返回（与原生 autograd 语义一致:
        # mean/rstd 无梯度边）。
        out = _NativeLayerNormFn.apply(input, normalized_shape, weight,
                                       bias, eps)
        with torch.no_grad():
            _, mean, rstd = _forward_stats(input, normalized_shape, eps)
        return out, mean, rstd
    return _kfn("native_layer_norm")(
        input, normalized_shape, weight, bias, eps)


def native_layer_norm_direct_aten(input, normalized_shape, weight, bias,
                                  eps, out0, out1, out2):
    """CUDA **基键**直调 impl——``native_layer_norm.out`` 重载形态
    （C2 注入专用; 绑定与回环规避口径见 kernel.
    native_layer_norm_ppu_direct_out docstring; autocast 覆盖边界与
    linear 基键口径同——仅用于 C2 注入子进程, 生产注册仍 AutogradCUDA）。"""
    _bump()
    return _kfn("native_layer_norm_direct_out")(
        input, normalized_shape, weight, bias, eps, out0, out1, out2)


def _forward_stats(input, normalized_shape, eps):
    """no-grad 统计量重算（mean/rstd 返回语义; 复用 backend 委托）。"""
    with torch.no_grad():
        return _kfn("native_layer_norm")(
            input, normalized_shape, None, None, eps)


def register_a1(dispatch_key: str = "AutogradCUDA",
                counter: dict | None = None,
                platform=None) -> torch.library.Library:
    """注册 native_layer_norm 到 aten；Library 必须保持引用。

    dispatch_key: 默认 AutogradCUDA（thead 范式, 自带反向;
    见文件头「为什么不用基键 CUDA」）。"""
    global _LIB, _KERNEL, _PLATFORM
    backend = _backend_for(dispatch_key, platform)
    if not _probe_ok(backend):
        raise RuntimeError(
            f"register_a1 backend={getattr(backend, '__name__', backend)!r}, "
            f"dispatch_key={dispatch_key!r} 需要可用的目标设备")
    _KERNEL, _PLATFORM = backend, backend.PLATFORM
    # 基键 CUDA → 直调 impl（C2 注入口径; 其余键 → 生产 impl）
    base_fn = native_layer_norm_direct_aten if dispatch_key == "CUDA" \
        else native_layer_norm_aten
    fn = base_fn
    if counter is not None:
        def fn(*args, **kwargs):
            counter["n"] = counter.get("n", 0) + 1
            return base_fn(*args, **kwargs)
    _LIB = torch.library.Library("aten", "IMPL")
    if backend is _ascend:
        for key in ("AutogradPrivateUse1", "PrivateUse1"):
            _LIB.impl("native_layer_norm", fn, key)
        return _LIB
    # ⚠️ 基键（C2 注入）只绑 ``native_layer_norm.out`` 重载（softmax.int
    # 同款重载名绑定口径）: 裸名绑定会连 ``.default`` 一并拦截 → 直调
    # 内部无法再达原生（RecursionError 实证）; ``.default`` 无法经
    # Library.impl 单独绑定（"default is not a legal overload name"）。
    # 生产（AutogradCUDA）保持历史裸名绑定不变。
    overload = "native_layer_norm.out" if dispatch_key == "CUDA" \
        else "native_layer_norm"
    _LIB.impl(overload, fn, dispatch_key)
    return _LIB


register = register_a1
