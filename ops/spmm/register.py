# 注册: 路线 A1（torch 算子替换 · aten 私有稀疏原语宿主）。
#
# 宿主绑定（issue #57/#66）: torch.sparse.mm 默认入口绑定 ``aten::_sparse_mm``
# （torch/sparse/__init__.py）; torch.spmm 在本栈与 torch.mm **不是**同一对象
# （P800 实测 `torch.spmm is torch.mm` == False; thead-ppu 上为别名）——
# 两者均不注册, 稠密行为保留。
#
# 注册 key = **AutogradCUDA**（thead-ppu 首平台范式, 自带反向; known-issues
# #19.3 inference_mode 零命中为平台边界）。P800 上 `_sparse_mm` 的 CUDA 键是
# CompositeImplicitAutograd（原生 autograd 公式的布局转换在 XMLIR 缺 kernel,
# 见 FlagGems PR #10346 的同类结论）→ 不能借原生反向, 与 thead-ppu 同构地
# 自建 autograd.Function。
#
# autograd: 自建反向（d_vals/dB 走 COO 组合, 与 reference 同式, 无同键递归）。
#
# 调用计数: pid 分片文件（docs/testing.md「pid 分片」）。
#
# 平台（issue #66 第二平台接入, embedding/MERGE.md 七步范式）:
#   _BACKENDS + 栈身份路由（AutogradCUDA/CUDA 双候选: torch_xmlir 可导入 →
#   p800; 设备名含 PPU → thead; 进程级缓存, embedding 同款）。
from __future__ import annotations

import importlib.util
import json
import os

import torch

CALL_COUNT = {"_sparse_mm": 0}
_COUNT_BASE = os.environ.get("A1_SPARSE_MM_COUNT_FILE")
COUNT_FILE = f"{_COUNT_BASE}.{os.getpid()}" if _COUNT_BASE else None

_LIB = None
_KERNEL = None          # 注册时绑定的平台 backend 模块（中性 API）
_PLATFORM = None


def _bump() -> None:
    CALL_COUNT["_sparse_mm"] = CALL_COUNT.get("_sparse_mm", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE) as f:
                counts = json.load(f)
        except (OSError, ValueError):
            pass
        counts["_sparse_mm"] = counts.get("_sparse_mm", 0) + 1
        with open(COUNT_FILE, "w") as f:
            json.dump(counts, f)


try:  # 包态: ops.spmm.kernel.*
    from .kernel import platform as _platform_mod
    from .kernel import ascend910 as _ascend
    from .kernel import p800_kunlunxin as _p800
    from .kernel import thead_ppu as _thead
except ImportError:  # 脚本态: OP_DIR 在 sys.path（injection 同款）
    from kernel import platform as _platform_mod
    from kernel import ascend910 as _ascend
    from kernel import p800_kunlunxin as _p800
    from kernel import thead_ppu as _thead

_BACKENDS = {"thead-ppu": _thead, "p800-kunlunxin": _p800,
             "ascend910": _ascend}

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
                f"未知 platform={platform!r}; 已支持: {sorted(_BACKENDS)}")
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
    if backend is _thead:
        try:
            return any("PPU" in torch.cuda.get_device_name(i)
                       for i in range(torch.cuda.device_count()))
        except Exception:
            return False
    return False


class _SparseMmFn(torch.autograd.Function):
    """index_add 组合 forward + COO 组合反向（稀疏结构视为常量）。"""

    @staticmethod
    def forward(ctx, csr, dense):
        ctx.save_for_backward(csr, dense)
        if _KERNEL is not None:
            return _platform_mod.spmm(_KERNEL, csr, dense)
        # 未注册: thead 交付实现（内部平台守卫显式报错, 经模块属性
        # 解析以便测试 stub）
        return _thead.spmm_ppu(csr, dense)

    @staticmethod
    def backward(ctx, grad_out):
        csr, dense = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        if _KERNEL is not None:
            try:
                d_vals, dB = _platform_mod.spmm_backward(
                    _KERNEL, csr, dense, grad_out,
                    need_vals=ctx.needs_input_grad[0],
                    need_dense=ctx.needs_input_grad[1])
            except TypeError:
                d_vals, dB = _platform_mod.spmm_backward(
                    _KERNEL, csr, dense, grad_out)
        else:
            d_vals, dB = _thead.spmm_backward_ppu(csr, dense, grad_out)
        # dA: CSR values 张量（稀疏结构常量, autograd 语义）
        dA = torch.sparse_csr_tensor(
            csr.crow_indices(), csr.col_indices(), d_vals, csr.shape,
            device=csr.device) if (ctx.needs_input_grad[0]
                                   and d_vals is not None) else None
        return dA, (dB if ctx.needs_input_grad[1] else None)


def _native_fallback_keyset(t: torch.Tensor):
    """非 CSR 输入的原生回退键集（按输入设备取后端键）。

    生产注册在 AutogradCUDA——后端键 redispatch 直达原生 kernel, 无回环
    （评审 2026-11-30 第 1 点: 非 CSR 输入必须继续走原生路径, 注册前
    可运行的 COO × dense 不因注册而破坏）。"""
    backend = {"cuda": "CUDA", "npu": "PrivateUse1",
               "cpu": "CPU"}.get(t.device.type, "CUDA")
    return torch._C.DispatchKeySet(getattr(torch._C.DispatchKey, backend))


def _sparse_mm_aten(self, dense, counter=None):
    """aten::_sparse_mm(Tensor self, Tensor dense) -> Tensor

    注册范围收窄（评审 2026-11-30 第 1 点）: 仅 CSR 输入进入本交付实现;
    非 CSR（COO 等）走原生路径（注册前可运行的调用不因注册而破坏）。
    CSR 混 dtype 显式报错（不再静默接受 fp32 CSR + fp16 dense）。

    计数语义（评审 2026-11-30 第二轮第 1 点）: `_bump` 与 counter 仅在
    **布局与 dtype 守卫通过之后**（即真正执行交付 CSR 实现的调用）触发
    ——COO 原生回退与混 dtype 拒绝不计数。
    """
    if getattr(self, "layout", None) is not torch.sparse_csr:
        keyset = _native_fallback_keyset(self)
        return torch.ops.aten._sparse_mm.default.redispatch(
            keyset, self, dense)
    if self.dtype != dense.dtype:
        raise ValueError(
            f"spmm expects self and dense to have the same dtype, got "
            f"{self.dtype} and {dense.dtype}")
    # 计数语义（评审 2026-11-30 第三轮第 1 点）: **成功返回**的 CSR 调用
    # 才计入交付命中（守卫后、平台/形状校验失败与异常路径均不计数;
    # 尝试数排查可用 hit_times 之外的独立通道另行扩展）
    if torch.is_grad_enabled() and isinstance(self, torch.Tensor) \
            and (dense.requires_grad or self.values().requires_grad):
        out = _SparseMmFn.apply(self, dense)
        _bump()
        if counter is not None:
            counter["n"] = counter.get("n", 0) + 1
        return out
    if _KERNEL is not None:
        out = _platform_mod.spmm(_KERNEL, self, dense)
        _bump()
        if counter is not None:
            counter["n"] = counter.get("n", 0) + 1
        return out
    # 未注册（无平台栈绑定）: 走 thead 交付实现——其内部平台守卫在
    # 非 PPU 环境显式报错（含平台标识, 不劫持原生、不静默; 评审 CPU
    # 等价注册复现回归）。经模块属性解析以便测试 stub。
    out = _thead.spmm_ppu(self, dense)
    _bump()
    if counter is not None:
        counter["n"] = counter.get("n", 0) + 1
    return out


def register_a1(dispatch_key: str = "AutogradCUDA",
                counter: dict | None = None,
                platform=None) -> torch.library.Library:
    """注册 _sparse_mm 到 aten；Library 必须保持引用。

    counter 经参数传入 impl（而非外层 wrapper 预递增）: 计数发生在
    布局/dtype 守卫通过之后——仅真正执行交付 CSR 实现的调用计数
    （评审 2026-11-30 第二轮第 1 点: COO 原生回退不计数, 训练验收单独
    统计交付实现命中）。
    """
    global _LIB, _KERNEL, _PLATFORM
    backend = _backend_for(dispatch_key, platform)
    if not _probe_ok(backend):
        raise RuntimeError(
            f"register_a1 backend={backend.PLATFORM!r}, "
            f"dispatch_key={dispatch_key!r} 需要可用的目标设备")
    _KERNEL, _PLATFORM = backend, backend.PLATFORM
    fn = _sparse_mm_aten
    if counter is not None:
        def fn(self, dense):
            return _sparse_mm_aten(self, dense, counter=counter)
    _LIB = torch.library.Library("aten", "IMPL")
    if backend is _ascend:
        for key in ("AutogradPrivateUse1", "PrivateUse1"):
            _LIB.impl("_sparse_mm", fn, key)
    else:
        _LIB.impl("_sparse_mm", fn, dispatch_key)
    return _LIB


# 统一入口别名（与 A2/B 插件约定对齐）
register = register_a1
