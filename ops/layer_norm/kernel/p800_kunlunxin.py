"""P800 (Kunlunxin XMLIR) layer_norm backend — native 委托（复用路线）。

台账结论（issue #64; probes/p800_dense_sparse_probe.py 真机取证, 物理 XPU2,
2026-11-29; 原始 JSON 的 `layer_norm_native` 项）:

- ``aten::layer_norm`` 原生可用: 组合分解 → 厂商 ``native_layer_norm``
  （fp16 rel 3.7e-4 / bf16 2.1e-3 / fp32 1.1e-7, 含冻结非单位 weight、
  仅输入/仅 weight/仅 bias 求梯度）。
- **数值边界**: 厂商 kernel 方差在 ``|mean| >> std`` 时失稳
  （fp16 c=1000 偏移下 rel 8.3e-2 / fp32 3.6e-2; fp32 近常量行 rstd 绝对
  误差可达 47）。→ 提供 ``LN_P800_STABLE=1`` opt-in 稳定路径（两遍 fp32
  组合, 无数据依赖分支的默认路径仍为原生委托, 避免每次 .item() 同步）。

- 生产路径**委托原生**（redispatch 键口径见 PLATFORM.md）: redispatch 到**后端键 CUDA** → 组合分解 → 厂商 native_layer_norm。
"""
from __future__ import annotations

import importlib.util
import os

import torch

PLATFORM = "p800-kunlunxin"
_OP = "layer_norm"   # 绑定校验错误信息引用（审阅 2026-12-03 第 1 点: {"title"} 曾为未定义名 → NameError）
SUPPORTED_DEVICE_TYPES = ("cuda",)  # XMLIR 将 XPU 呈现为 CUDA 张量
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_HAS_KUNLUNXIN_STACK = None


def _has_kunlunxin_stack() -> bool:
    """进程级 XMLIR 栈识别（与 ops/embedding/kernel/p800_kunlunxin.py 同款）。"""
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


# 注册守卫用能力探测声明 (attr, fn)（ops/embedding/kernel/p800_kunlunxin.py 同款）
_DEVICE_PROBE = ("cuda", (lambda: __import__("torch") and torch.cuda.is_available()))


def _validate(ts) -> None:
    """绑定校验: XMLIR 栈 + CUDA 呈现 + 支持的 dtype（其余由 register 层回退）。"""
    if not _has_kunlunxin_stack():
        raise RuntimeError(
            f"{_OP} 是 PLATFORM={PLATFORM!r} 绑定实现，当前环境无 XMLIR 栈"
            "（见 ops/layer_norm/PLATFORM.md）")
    for name_, t_ in ts:
        if t_ is None:
            continue
        if t_.device.type not in SUPPORTED_DEVICE_TYPES or not _device_is_p800(t_.device):
            raise RuntimeError(
                f"{_OP} 是 PLATFORM={PLATFORM!r} 绑定实现，"
                f"{name_} 在 {t_.device!r}（非 XMLIR 栈）")
        if t_.dtype not in SUPPORTED_DTYPES:
            raise RuntimeError(
                f"{_OP} {name_}.dtype={t_.dtype} 不支持；"
                f"支持: {[str(d) for d in SUPPORTED_DTYPES]}"
                "（其他 dtype 由 register 层走原生回退）")


def _validate_shapes(input: torch.Tensor, normalized_shape, weight, bias) -> None:
    """ATen 形状契约（与 torch 原生同文案的 ``RuntimeError``）。

    XMLIR 定制的原生 kernel 对非法 ``normalized_shape`` 抛 ``ValueError``，
    对与 ``normalized_shape`` 不一致的 weight / bias 不做校验、静默接受
    （issue #88 真机取证，2026-12-19）。委托前显式校验：非法形状按 ATen
    口径报错，不再把厂商的异常类型和不校验行为带给调用方。"""
    ns = list(normalized_shape)
    if not ns:
        raise RuntimeError(
            "Expected normalized_shape to be at least 1-dimensional, i.e., "
            "containing at least one element, but got normalized_shape = []")
    tail = (tuple(input.shape[input.dim() - len(ns):])
            if input.dim() >= len(ns) else None)
    if tail != tuple(ns):
        raise RuntimeError(
            "Given normalized_shape=[" + ", ".join(map(str, ns))
            + "], expected input with shape [*, " + ", ".join(map(str, ns))
            + "], but got input of size[" + ", ".join(map(str, input.shape)) + "]")
    for name_, t_ in (("weight", weight), ("bias", bias)):
        if t_ is not None and tuple(t_.shape) != tuple(ns):
            raise RuntimeError(
                "Expected " + name_ + " to be of same shape as normalized_shape, "
                "but got " + name_ + " of shape [" + ", ".join(map(str, t_.shape))
                + "] and normalized_shape = [" + ", ".join(map(str, ns)) + "]")


def layer_norm(input: torch.Tensor, normalized_shape, weight, bias,
               eps: float = 1e-5) -> torch.Tensor:
    """P800 生产实现: 委托原生 ``aten::layer_norm``（后端键 CUDA redispatch）。

    ``LN_P800_STABLE=1`` 时走稳定路径: 两遍 fp32 组合（mean → 中心化方差 →
    rsqrt → 仿射）, 在大均值偏移下保持 fp32 精度（原生 kernel 单遍方差在该
    场景失稳, 见文件头取证）。"""
    _validate([("input", input), ("weight", weight), ("bias", bias)])
    _validate_shapes(input, normalized_shape, weight, bias)
    keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
    if os.environ.get("LN_P800_STABLE") == "1":
        return _stable(input, normalized_shape, weight, bias, eps)[0]
    return torch.ops.aten.layer_norm.default.redispatch(
        keyset, input, list(normalized_shape), weight, bias, eps, False)


def layer_norm_stats(input: torch.Tensor, normalized_shape, weight, bias,
                     eps: float = 1e-5):
    """forward 统计对: 借道 ``aten::native_layer_norm`` 原生三元组
    （P800 平台契约: mean/rstd keepdim 形状、恒 fp32）。"""
    _validate([("input", input), ("weight", weight), ("bias", bias)])
    _validate_shapes(input, normalized_shape, weight, bias)
    keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
    if os.environ.get("LN_P800_STABLE") == "1":
        # 完整三元组（out, keepdim mean, keepdim rstd——与原生
        # native_layer_norm.default 同契约; 审阅 2026-12-05 第 3 点:
        # 此前 [1:] 丢 output → 注册入口解包 "expected 3, got 2"）
        return _stable(input, normalized_shape, weight, bias, eps)
    return torch.ops.aten.native_layer_norm.default.redispatch(
        keyset, input, list(normalized_shape), weight, bias, eps)


def layer_norm_backward(grad_out: torch.Tensor, input: torch.Tensor,
                        normalized_shape, mean: torch.Tensor,
                        rstd: torch.Tensor, weight, bias,
                        masks=(True, True, True)):
    """P800 反向: 委托原生 ``aten::native_layer_norm_backward``（真机可用;
    given mean/rstd —— 稳定路径的准确统计量同样被原生 backward 消费）。"""
    _validate([("input", input), ("weight", weight), ("bias", bias)])
    keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
    return torch.ops.aten.native_layer_norm_backward.default.redispatch(
        keyset, grad_out.contiguous(), input, list(normalized_shape),
        mean, rstd, weight, bias, list(masks))


def _stable(input: torch.Tensor, normalized_shape, weight, bias, eps: float):
    """两遍 fp32 稳定路径: mean → (x−mean)² → rsqrt（无单遍抵消）。"""
    dims = tuple(range(input.dim() - len(normalized_shape), input.dim()))
    xf = input.float()
    mu = xf.mean(dims, keepdim=True)
    d = xf - mu
    rstd = torch.rsqrt(d.pow(2).mean(dims, keepdim=True) + eps)
    y = d * rstd
    if weight is not None:
        y = y * weight.float()
    if bias is not None:
        y = y + bias.float()
    # mean/rstd 契约: keepdim + fp32（与原生一致; 审阅 2026-12-05 第 3 点:
    # 此前 reshape(flat, 1) 在 3D 输入下破坏 keepdim 形状 (2,3,1)→(6,1)——
    # 与 native_layer_norm 的同款修复统一, 直接返回 keepdim 张量）
    return (y.to(input.dtype), mu.float(), rstd.float())


# ── P800 基键直调（与 thead-ppu 同构移植, 审阅 2026-12-03 第 1 点:
#    直调入口须跟随选中的后端; _validate 调用已适配 p800 签名）──

def layer_norm_p800_direct(input: torch.Tensor, normalized_shape, weight,
                          bias, eps: float = 1e-5):
    """【P800 移植】与 thead-ppu 同构（审阅 2026-12-03 第 1 点: 直调入口跟随选中的后端）。\n    CUDA **基键**直调（C2 注入口径——基键注册后同名 redispatch 重入
    自身, 必须绕开 aten::layer_norm）。原生 layer_norm 即 native_layer_norm
    包装（成对委托, thead-ppu-c2 真机逐位一致实证 2026-11-28 卡10）。

    本实现显式走 ``native_layer_norm.out``——同进程若亦注册
    ops.native_layer_norm（C2 全量注册即如此）, 该调用落入其 ``.out``
    基键直调（族行为: engine → aten::layer_norm（注入）→
    native_layer_norm.out（注入）→ 厂商 kernel, 双 ATen 入口同链路
    消费, 命中分别计数）; 若 native_layer_norm 未注册则直达原生
    ``.out``（逐位一致）。"""
    _validate([("input", input), ("weight", weight), ("bias", bias)])
    _validate_shapes(input, normalized_shape, weight, bias)
    ns = list(normalized_shape)
    out = torch.empty(input.shape, dtype=input.dtype, device=input.device)
    nred = len(ns)
    stat_shape = input.shape[:input.dim() - nred] + (1,) * nred
    mean = torch.empty(stat_shape, dtype=torch.float32, device=input.device)
    rstd = torch.empty(stat_shape, dtype=torch.float32, device=input.device)
    torch.ops.aten.native_layer_norm.out(
        input, ns, weight, bias, eps, out0=out, out1=mean, out2=rstd)
    return out
