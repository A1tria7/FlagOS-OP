"""P800 (Kunlunxin XMLIR) native_layer_norm backend — native 委托（复用路线）。

台账结论（issue #64; probes/p800_dense_sparse_probe.py 真机取证, 物理 XPU2,
2026-11-29; 原始 JSON 的 `native_layer_norm_native` 项）:

- ``aten::native_layer_norm`` 原生可用（XMLIR 厂商 kernel）:
  三返回值齐备; out fp16 rel 3.7e-4 / bf16 2.1e-3 / fp32 1.1e-7;
  mean/rstd **keepdim 形状、恒 float32**（本栈平台契约, 与 CPU ATen 一致、
  与 CUDA ATen 的展平 (N,) 不同; 安装版 FlagGems 则为 (M,) + 输入 dtype——
  三方 shape/dtype 契约互不相同, 本后端保持原生契约原样返回）。
- 反向 ``aten::native_layer_norm_backward`` 原生可用（真机梯度对拍通过）。
- **数值边界**: 同 layer_norm（单遍方差, ``|mean| >> std`` 失稳; fp32 近常量行
  rstd 绝对误差可达 47）→ ``LN_P800_STABLE=1`` opt-in 稳定路径。

- 生产路径**委托原生**（redispatch 键口径见 PLATFORM.md）: redispatch 到**后端键 CUDA** → XMLIR 厂商 kernel（本算子注册在 AutogradCUDA, 不占 CUDA 键, 与直调逐位一致）。
"""
from __future__ import annotations

import importlib.util
import os

import torch

PLATFORM = "p800-kunlunxin"
_OP = "native_layer_norm"   # 绑定校验错误信息引用（审阅 2026-12-03 第 1 点: {"title"} 曾为未定义名 → NameError）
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
            "（见 ops/native_layer_norm/PLATFORM.md）")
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


def native_layer_norm(input: torch.Tensor, normalized_shape, weight, bias,
                      eps: float = 1e-5):
    """P800 生产实现: 委托原生 ``aten::native_layer_norm``（三返回值原样:
    mean/rstd keepdim 形状、fp32——本栈平台契约）。"""
    _validate([("input", input), ("weight", weight), ("bias", bias)])
    _validate_shapes(input, normalized_shape, weight, bias)
    keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
    if os.environ.get("LN_P800_STABLE") == "1":
        return _stable(input, normalized_shape, weight, bias, eps)
    return torch.ops.aten.native_layer_norm.default.redispatch(
        keyset, input, list(normalized_shape), weight, bias, eps)


def native_layer_norm_backward(grad_out: torch.Tensor, input: torch.Tensor,
                               normalized_shape, mean: torch.Tensor,
                               rstd: torch.Tensor, weight, bias,
                               masks=(True, True, True)):
    """P800 反向: 委托原生 ``aten::native_layer_norm_backward``（真机可用;
    返回 (grad_input, grad_weight, grad_bias)）。"""
    _validate([("input", input), ("weight", weight), ("bias", bias)])
    keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
    return torch.ops.aten.native_layer_norm_backward.default.redispatch(
        keyset, grad_out.contiguous(), input, list(normalized_shape),
        mean, rstd, weight, bias, list(masks))


def _stable(input: torch.Tensor, normalized_shape, weight, bias, eps: float):
    """两遍 fp32 稳定路径（三返回值, mean/rstd 契约与原生一致: keepdim + fp32）。"""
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
    # mean/rstd 契约: keepdim + fp32（与原生一致; 审阅 2026-12-03 第 3 点:
    # 此前 reshape(flat, 1) 在 3D 输入下破坏 keepdim 形状 (2,3,1)→(6,1)——
    # keepdim 计算本身已是正确形状, 直接返回）
    return (y.to(input.dtype), mu.float(), rstd.float())


# ── P800 基键直调（与 thead-ppu 同构移植, 审阅 2026-12-03 第 1 点:
#    直调入口须跟随选中的后端; _validate 调用已适配 p800 签名）──

def native_layer_norm_p800_direct_out(input: torch.Tensor, normalized_shape,
                                     weight, bias, eps: float,
                                     out0: torch.Tensor, out1: torch.Tensor,
                                     out2: torch.Tensor):
    """【P800 移植】与 thead-ppu 同构（审阅 2026-12-03 第 1 点: 直调入口跟随选中的后端）。\n    CUDA **基键**直调 impl——绑定 ``native_layer_norm.out`` 重载
    （C2 注入口径）。

    背景与真机实证（thead-ppu-c2, 2026-11-28 卡10）:
      - 本算子为原语, CE 键集 redispatch 落到 ATen 组合分解, 与厂商
        kernel **不逐位**（三 dtype + 非连续实证）——不可用;
      - 裸名绑定会连 ``.default`` 一并拦截 → 直调内部无法再达原生
        （RecursionError 实证）; ``.default`` 无法经 Library.impl 单独
        绑定（"default is not a legal overload name"）;
      - 故只绑 ``.out`` 重载（softmax.int 同款重载名绑定口径）:
        ``.default`` 保持原生（逐位一致, 消费不中断）, ``.out`` 由本
        impl 借道原生 ``.default`` 后写回——无回环;
      - 成对消费计数: ``ops.layer_norm`` 基键直调显式走 ``.out``, 命中
        计入本算子（真机链路: engine → aten::layer_norm（注入）→
        native_layer_norm.out（注入）→ 厂商 kernel）; 直接 ``.default``
        消费为原生直通（基键口径边界, 如实登记）。
    """
    _validate([("input", input), ("weight", weight), ("bias", bias)])
    _validate_shapes(input, normalized_shape, weight, bias)
    res = torch.ops.aten.native_layer_norm.default(
        input, list(normalized_shape), weight, bias, eps)
    # 原生 .out 语义: 预分配 out 形状不符时自动调整（审阅 2026-12-03 第 3 点）
    out0.resize_(res[0].shape).copy_(res[0])
    out1.resize_(res[1].shape).copy_(res[1])
    out2.resize_(res[2].shape).copy_(res[2])
    return out0, out1, out2
