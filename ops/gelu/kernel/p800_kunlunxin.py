"""P800 (Kunlunxin XMLIR) gelu backend — 自研 Triton（FlagFix gelu-kunlunxin-pow 修复迁移）。

迁移来源（issue #64 台账 20; FLAG-OP/flag-fixes
`fixes/gelu-kunlunxin-pow` @ cfff6c85, 补丁 sha256 `65ffc3c7…`）:

- FlagFix 的修复 = FlagGems `_kunlunxin` GELU 家族把 `pow(x, 2.0)` 改 `x*x`
  （XPU3 上整数指数 pow 走 libdevice 调用, 慢 5.8–16.5×; 精度不增）。适用范围
  是安装版 FlagGems 的两个文件（before sha256 `6c53c738…` / `a3192f8d…`,
  与本容器逐字符一致）; **不适用于厂商 aten 路径**（`gelu_highprecision_nv`
  在厂商二进制里, patch 改不到）。
- 本后端的**额外真机发现**（probes/p800_dense_sparse_probe.json 的
  `gelu_flaggems_tanh` 项）: 安装版 FlagGems `gelu(tanh)` 在 `|x| ≳ 12.93`
  处输出 NaN（三 dtype 一致; 阈值与 `exp(2·inner)` 的 fp32 溢出点 inner≈88.7
  吻合, 指向 libdevice `tanh` 无饱和保护——机理为推断, 阈值为实测;
  known-issues #13 的「5.0 已修复」只在 |x|<4 成立）。pow 补丁不改变 tanh
  调用, 按补丁后源码推断 NaN 仍在。→ 本 kernel 迁移**写法规约**并加固:
  `x * x` 显式乘法 + **手写稳定 tanh** `1 − 2/(exp(2|x|)+1)`
  （IEEE inf 算术下溢出安全, thead-ppu 后端同款）, 不调用 libdevice tanh。

路由（**用实测结果划定**, `GELU_P800_IMPL` 可覆盖; 实测 2026-11-30,
8192² fp16, 8192² 暖态 100 iter, 物理 XPU2）:

  - **默认 native 委托**: 厂商 aten gelu(tanh) 2.54 ms vs 自研 Triton
    9.58 ms（3.8× 慢——xpu3 上本写法的 1D BLOCK=1024 无 unroll/向量化优化;
    FlagFix 的 pow 问题在厂商二进制里本就不存在）。厂商路径精度 fp16 rel
    2.7e-4 / fp32 ≤1.2e-7, 边界语义（-0.0 符号、次正规输出清零）见取证。
  - `GELU_P800_IMPL=triton`: 自研 kernel（迁移写法规约: x*x + 稳定 tanh,
    无 libdevice tanh 的 NaN 风险; perf 优化——BLOCK/多维/unroll 控制位——
    为后续工作, 见 reports/performance.md「遗留」）。
  - 布局/dtype 越界（非连续、非三 dtype、numel 超 int32）→ 原生回退。
"""
from __future__ import annotations

import importlib.util
import os

import torch
import triton
import triton.language as tl

PLATFORM = "p800-kunlunxin"
SUPPORTED_DEVICE_TYPES = ("cuda",)
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_HAS_KUNLUNXIN_STACK = None

_FALLBACK_KEYSET = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
# 基键（CUDA, C2 注入）注册标记: register.py 基键注册时置 True——native
# 委托的 CUDA redispatch 会重入自身（RecursionError）, 基键下必须显式
# opt-in Triton（GELU_P800_IMPL=triton）, 否则显式报错（不静默）;
# 生产注册（AutogradCUDA）不受影响（redispatch CUDA 落厂商 kernel）。
_BASE_KEY_REGISTERED = False
_SUPPORTED = (torch.float32, torch.float16, torch.bfloat16)
_INT32_MAX = 2**31 - 1


def _has_kunlunxin_stack() -> bool:
    global _HAS_KUNLUNXIN_STACK
    if _HAS_KUNLUNXIN_STACK is None:
        if importlib.util.find_spec("torch_xmlir") is None:
            _HAS_KUNLUNXIN_STACK = False
        else:
            try:
                import torch_xmlir  # noqa: F401

                _HAS_KUNLUNXIN_STACK = True
            except Exception:
                _HAS_KUNLUNXIN_STACK = False
    return _HAS_KUNLUNXIN_STACK


def _device_is_p800(device: torch.device) -> bool:
    if device.type not in SUPPORTED_DEVICE_TYPES:
        return False
    return _has_kunlunxin_stack()


# ── erf 的可用形式: flag_gems 的 tl_extra_shim（xtriton 适配过, FlagGems
# `_kunlunxin/ops/gelu.py` 同款模块级绑定的写法——核内直接引用该全局）──
def _load_erf():
    try:
        from flag_gems.utils import tl_extra_shim

        return tl_extra_shim.erf
    except Exception:
        pass
    return getattr(tl, "erf", None)


erf = _load_erf()


# 三条硬约束（templates/operator/README; known-issues #11/#15a/#15b）:
#   启动包 device 上下文 / 纯 elementwise 无 tl.sum 归约 / 不用 autotune。
def _device_ctx(dev):
    try:
        from flag_gems.runtime import torch_device_fn  # noqa: PLC0415

        return torch_device_fn.device(dev)
    except Exception:
        return torch.cuda.device(dev)


@triton.jit
def _tanh_stable(x):
    """手写稳定 tanh（known-issues #13 同款口径）。

    1 − 2/(exp(2|x|)+1) 在 IEEE inf 算术下溢出安全: x→+∞ 时 exp→inf、
    2/inf→0、结果→1; x=±inf/nan 行为与数学一致。不调用 libdevice tanh
    （P800 实测其在 |arg|≈88.7 处溢出为 NaN——本 kernel 存在的动因之一）。
    """
    ax = tl.abs(x)
    e = tl.exp(2.0 * ax)
    t = 1.0 - 2.0 / (e + 1.0)
    return tl.where(x >= 0, t, -t)


@triton.jit
def _gelu_fwd_none(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    x = tl.load(x_ptr + i, mask=m, other=0.0).to(tl.float32)
    y = x * 0.5 * (1.0 + erf(x * 0.7071067811865476))
    tl.store(y_ptr + i, y.to(y_ptr.dtype.element_ty), mask=m)


@triton.jit
def _gelu_fwd_tanh(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    x = tl.load(x_ptr + i, mask=m, other=0.0).to(tl.float32)
    # FlagFix gelu-kunlunxin-pow 写法规约: x*x 显式乘法（XPU3 上 int 指数
    # pow 走 libdevice, 慢 5.8x）, fp32 常量全程显式
    x2 = x * x
    inner = 0.7978845608028654 * (x + 0.044715 * x2 * x)
    y = 0.5 * x * (1.0 + _tanh_stable(inner))
    tl.store(y_ptr + i, y.to(y_ptr.dtype.element_ty), mask=m)


@triton.jit
def _gelu_bwd_none(g_ptr, x_ptr, dx_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    g = tl.load(g_ptr + i, mask=m, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + i, mask=m, other=0.0).to(tl.float32)
    x2 = x * x
    cdf = 0.5 * (1.0 + erf(x * 0.7071067811865476))
    pdf = tl.exp(-0.5 * x2) * 0.3989422804014327
    d = cdf + x * pdf
    tl.store(dx_ptr + i, (g * d).to(dx_ptr.dtype.element_ty), mask=m)


@triton.jit
def _gelu_bwd_tanh(g_ptr, x_ptr, dx_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    g = tl.load(g_ptr + i, mask=m, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + i, mask=m, other=0.0).to(tl.float32)
    x2 = x * x
    inner = 0.7978845608028654 * (x + 0.044715 * x2 * x)
    t = _tanh_stable(inner)
    sech2 = 1.0 - t * t
    du = 0.7978845608028654 * (1.0 + 0.134145 * x2)
    d = 0.5 * (1.0 + t) + 0.5 * x * sech2 * du
    tl.store(dx_ptr + i, (g * d).to(dx_ptr.dtype.element_ty), mask=m)


def _launch(kernel, n, *args, **kw):
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    kernel[grid](*args, n, BLOCK=BLOCK, **kw)


def _fallback(self: torch.Tensor, approximate: str) -> torch.Tensor:
    """原生 ATen gelu（后端键 CUDA 之下, 不经本注册）。"""
    return torch.ops.aten.gelu.default.redispatch(
        _FALLBACK_KEYSET, self, approximate=approximate)


def _fallback_backward(grad_output: torch.Tensor, self: torch.Tensor,
                       approximate: str) -> torch.Tensor:
    return torch.ops.aten.gelu_backward.default.redispatch(
        _FALLBACK_KEYSET, grad_output, self, approximate=approximate)


def _eligible(t: torch.Tensor) -> bool:
    return (t.layout == torch.strided and t.dtype in _SUPPORTED
            and t.is_contiguous() and 0 < t.numel() <= _INT32_MAX)


def _impl() -> str:
    """默认 native（实测划定, 见文件头「路由」）; triton 为显式 opt-in。"""
    return os.environ.get("GELU_P800_IMPL", "native")


# Triton 实际命中计数（fwd/bwd）: 判卷/验收侧验证「opt-in 真的走了
# Triton」的硬证据（评审 2026-11-30 第 2 点——--impl triton 曾被默认
# native 路由吞掉, 命中无实证）。
_TRITON_HITS = {"fwd": 0, "bwd": 0}


def triton_hits() -> dict:
    return dict(_TRITON_HITS)


def _fallback_condition(self) -> str:
    """返回 gelu 路由回落的具体条件（无回落条件时返回空串）。"""
    if _impl() == "native":
        return "GELU_P800_IMPL=native（默认路由）"
    if erf is None:
        return "erf 不可用（triton 依赖缺失）"
    if not _has_kunlunxin_stack():
        return "栈探测失败"
    if not _device_is_p800(self.device):
        return "设备非 P800 呈现"
    if not _eligible(self):
        return "布局/dtype/规模不合格"
    return ""


def gelu(self: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    """P800 生产实现: 自研 Triton（修复迁移）或原生委托（GELU_P800_IMPL）。"""
    if approximate not in ("none", "tanh"):
        raise ValueError(f"approximate must be 'none' or 'tanh', got {approximate!r}")
    if _BASE_KEY_REGISTERED and _impl() == "native":
        raise RuntimeError(
            "gelu 基键（CUDA）注册下 native 委托不可用: 回退的 CUDA "
            "redispatch 会重入自身（RecursionError）——请显式 "
            "GELU_P800_IMPL=triton（opt-in, 无回环）后再注册基键; "
            "生产注册仍 AutogradCUDA（默认 native）")
    # 基键（C2 注入）下 Triton 路径的形状/布局适配（审阅 2026-12-03:
    # 空张量与非连续布局不得落入同名 CUDA redispatch 的重入风险）:
    #   - 空张量/0 维: empty_like 直返（无元素可写, 与 Triton 路径
    #     语义一致——原先走 fallback → 基键下被守卫拦截）;
    #   - 非连续: ``contiguous()`` 后进 Triton（逐元素值不变 → 输出
    #     与原生逐位一致; triton_level 同款处理）。
    was_scalar = False
    if _BASE_KEY_REGISTERED:
        # 零元素: 无可写 → empty_like 直返（审阅 2026-12-05 第 4 点）
        if self.numel() == 0:
            return torch.empty_like(self)
        # 标量（0 维, numel=1）: 有一个元素——必须参与计算（此前
        # dim()==0 误判为空 → 返回未写入的 empty_like, 1.0 → ~0 而非
        # 0.841345）; reshape 成 1 元素参与 Triton, 结果还原 0 维形状
        was_scalar = self.dim() == 0
        if was_scalar:
            self = self.reshape(1)
        if not self.is_contiguous():
            self = self.contiguous()
    condition = _fallback_condition(self)
    if condition:
        if _BASE_KEY_REGISTERED:
            # 基键（CUDA）注册接管了同名算子——回落将 redispatch 重入自身。
            # 显式报错（复审 2026-12-15 第 2 点: 缺 erf/不支持 dtype 等条件
            # 下曾直接回落 → 同一注册函数再次进入）; Triton 前置条件需先
            # 满足（依赖/设备/布局）。生产 AutogradCUDA 注册不受影响。
            raise RuntimeError(
                f"gelu 基键（CUDA）注册下 Triton 前置条件不满足: {condition}"
                "——native 委托会重入同名 CUDA 键, 请在满足 Triton 条件的"
                "环境中使用（或改用生产 AutogradCUDA 注册）")
        got = _fallback(self, approximate)
        return got.reshape(()) if was_scalar else got
    out = torch.empty_like(self)
    n = self.numel()
    fwd = _gelu_fwd_none if approximate == "none" else _gelu_fwd_tanh
    with _device_ctx(self.device):  # ← 硬约束 known-issues #11
        _launch(fwd, n, self, out)
    _TRITON_HITS["fwd"] += 1
    return out.reshape(()) if was_scalar else out


def gelu_backward(grad_output: torch.Tensor, self: torch.Tensor,
                  approximate: str = "none") -> torch.Tensor:
    if approximate not in ("none", "tanh"):
        raise ValueError(f"approximate must be 'none' or 'tanh', got {approximate!r}")
    if _BASE_KEY_REGISTERED and _impl() == "native":
        raise RuntimeError(
            "gelu_backward 基键（CUDA）注册下 native 委托不可用: 回退的 "
            "CUDA redispatch 会重入自身——请显式 GELU_P800_IMPL=triton "
            "（opt-in, 无回环）后再注册基键; 生产注册仍 AutogradCUDA")
    # 基键（C2 注入）下 Triton 路径的形状/布局适配（与 forward 同式:
    # 空张量 empty_like 直返; 非连续 contiguous() 后进 Triton——逐元素
    # 值不变, 梯度与原生逐位一致; 不得落入同名 CUDA redispatch 重入）
    was_scalar = False
    if _BASE_KEY_REGISTERED:
        # 零元素: ATen gelu_backward 契约为**单个 Tensor**（此前返回
        # 二元组违反契约; 审阅 2026-12-05 第 4 点）
        if self.numel() == 0:
            return torch.empty_like(grad_output)
        was_scalar = self.dim() == 0
        if was_scalar:
            self = self.reshape(1)
            grad_output = grad_output.reshape(1)
        if not self.is_contiguous():
            self = self.contiguous()
        if not grad_output.is_contiguous():
            grad_output = grad_output.contiguous()
    condition = _fallback_condition(self)
    if not condition:
        # 反向附加条件（grad 侧对齐）
        if (not _eligible(grad_output) or grad_output.dtype != self.dtype
                or grad_output.shape != self.shape):
            condition = "梯度布局/dtype/形状与输入不对齐"
    if condition:
        if _BASE_KEY_REGISTERED:
            raise RuntimeError(
                f"gelu_backward 基键（CUDA）注册下 Triton 前置条件不满足: "
                f"{condition}——native 委托会重入同名 CUDA 键, 请在满足 "
                "Triton 条件的环境中使用（或改用生产 AutogradCUDA 注册）")
        dx = _fallback_backward(grad_output, self, approximate)
        return dx.reshape(()) if was_scalar else dx
    dx = torch.empty_like(self)
    n = self.numel()
    bwd = _gelu_bwd_none if approximate == "none" else _gelu_bwd_tanh
    with _device_ctx(self.device):  # ← 硬约束 known-issues #11
        _launch(bwd, n, grad_output, self, dx)
    _TRITON_HITS["bwd"] += 1
    return dx.reshape(()) if was_scalar else dx


# 注册守卫用能力探测声明 (attr, fn)
_DEVICE_PROBE = ("cuda", (lambda: __import__("torch") and torch.cuda.is_available()))
