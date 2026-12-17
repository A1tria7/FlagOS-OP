# Ascend 910 dense 组公共实现（issues #72/#73 交付）。
#
# 设计口径（issue #72「优先复用 FlagGems 或 torch_npu 已有实现」）:
#   - linear / matmul: 复刻 ATen 原生组合分解（addmm/mm/bmm/mv/dot）,
#     与原生 CompositeImplicitAutograd 路径同语义、同厂商 kernel;
#   - layer_norm 家族 / softmax 家族: 用 ATen 归约组合表达（CANN 原生
#     逐元素/归约 kernel），fp32 统计量口径与 torch_npu 原生一致
#     （mean/rstd 恒 fp32）;
#   - gelu: 默认复用 FlagGems 5.3.5 已修复的 CANN 实现（wt-2026-09-10
#     #5867: pow 指数写 2.0，规避 CANN libdevice (fp32,int32) 查表
#     KeyError）；flag_gems 缺席时退化为同样的 float 指数 torch 组合。
#
# 平台绑定: 仅 npu 设备 + torch_npu 栈。所有实现只调用**不同名**的
# ATen 算子（或 FlagGems 函数），从注册在 aten::<op> 的 Python impl
# 内部调用不会重入自身（无同键递归）。
from __future__ import annotations

import importlib.util
import math

import torch

PLATFORM = "ascend910"
SUPPORTED_DEVICE_TYPES = ("npu",)
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_HAS_ASCEND_STACK = None


def has_ascend_stack() -> bool:
    """进程级 torch_npu 栈识别（ops/embedding/kernel/ascend910.py 同款）。"""
    global _HAS_ASCEND_STACK
    if _HAS_ASCEND_STACK is None:
        if importlib.util.find_spec("torch_npu") is None:
            _HAS_ASCEND_STACK = False
        else:
            try:
                import torch_npu  # noqa: F401

                _HAS_ASCEND_STACK = True
            except Exception:  # noqa: BLE001
                _HAS_ASCEND_STACK = False
    return _HAS_ASCEND_STACK


def device_is_ascend(device: torch.device) -> bool:
    return device.type in SUPPORTED_DEVICE_TYPES and has_ascend_stack()


def validate(op: str, tensors, dtypes=SUPPORTED_DTYPES) -> None:
    """绑定校验（其余 dtype/形态由调用方显式回退或报错）。"""
    if not has_ascend_stack():
        raise RuntimeError(
            f"{op} 是 PLATFORM={PLATFORM!r} 绑定实现，当前环境无 torch_npu"
            " 栈（见各算子 PLATFORM.md）")
    for name, value in tensors:
        if value is None:
            continue
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{op} {name} 必须是 Tensor")
        if not device_is_ascend(value.device):
            raise RuntimeError(
                f"{op} 是 PLATFORM={PLATFORM!r} 绑定实现，"
                f"{name} 在 {value.device!r}（非 Ascend NPU）")
        if value.dtype not in dtypes:
            raise RuntimeError(
                f"{op} ascend910 backend 不支持 {name}.dtype={value.dtype}；"
                f"支持: {[str(d) for d in dtypes]}")


def sync(device) -> None:
    torch.npu.synchronize(torch.device(device))


# ── linear ──────────────────────────────────────────────────────────────

def linear(input: torch.Tensor, weight: torch.Tensor,
           bias: torch.Tensor | None = None) -> torch.Tensor:
    """aten::linear 的原生组合分解（ATen LinearAlgebra 同式）。

    2D/3D 批维常规形态: reshape 2D + addmm（带 bias）/ mm（无 bias）;
    weight 1D: 原生即矩阵乘向量（dot/mv/折叠 matmul）; 末维不匹配:
    matmul(input, weight.t())。K=0/N=0 用前导维乘积求行数，无 -1 歧义。
    """
    validate("linear", [("input", input), ("weight", weight),
                        ("bias", bias)])
    if input.dim() == 0 or weight.dim() == 0:
        raise RuntimeError(
            "both arguments to linear need to be at least 1D, but they are "
            f"{input.dim()}D and {weight.dim()}D")
    if weight.dim() == 1:
        if bias is not None:
            raise RuntimeError("mat2 must be a matrix, got 1-D tensor")
        if input.dim() == 1:
            return torch.dot(input, weight)
        if input.dim() == 2:
            return torch.mv(input, weight)
        return torch.matmul(input, weight)
    if input.shape[-1] == weight.shape[1]:
        rows = 1
        for s in input.shape[:-1]:
            rows *= s
        input_2d = input.reshape(rows, input.shape[-1])
        out_2d = (torch.addmm(bias, input_2d, weight.t())
                  if bias is not None else torch.mm(input_2d, weight.t()))
        return out_2d.reshape(input.shape[:-1] + (weight.shape[0],))
    out = torch.matmul(input, weight.t())
    if bias is not None:
        out = out + bias
    return out


# ── matmul ──────────────────────────────────────────────────────────────

def _batch_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """批维广播后的 GEMM（bmm 语义; 与 aten::matmul ND 路径一致）。"""
    batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    m, k = a.shape[-2], a.shape[-1]
    k2, n = b.shape[-2], b.shape[-1]
    a3 = a.expand(*batch, m, k) if a.dim() > 2 else \
        a.reshape(*((1,) * len(batch)), m, k).expand(*batch, m, k)
    b3 = b.expand(*batch, k2, n) if b.dim() > 2 else \
        b.reshape(*((1,) * len(batch)), k2, n).expand(*batch, k2, n)
    flat = 1
    for s in batch:
        flat *= s
    out = torch.bmm(a3.reshape(flat, m, k), b3.reshape(flat, k2, n))
    return out.reshape(*batch, m, n)


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """aten::matmul 的分形态原生组合（dot/mv/mm/bmm/广播 bmm）。"""
    validate("matmul", [("self", a), ("other", b)])
    if a.dim() == 1 and b.dim() == 1:
        return torch.dot(a, b)
    if a.dim() == 2 and b.dim() == 2:
        return torch.mm(a, b)
    if a.dim() == 1:
        return _batch_matmul(a.unsqueeze(-2), b).squeeze(-2)
    if b.dim() == 1:
        return _batch_matmul(a, b.unsqueeze(-1)).squeeze(-1)
    return _batch_matmul(a, b)


# ── layer_norm 家族 ─────────────────────────────────────────────────────

def _ln_dims(input: torch.Tensor, normalized_shape) -> tuple:
    return tuple(range(input.dim() - len(normalized_shape), input.dim()))


def _validate_normalized_shape(op: str, input: torch.Tensor,
                               normalized_shape, weight, bias) -> tuple:
    """normalized_shape / weight / bias 形状校验（原生拒绝口径）。

    原生 torch_npu 对 ``input=(2,3), normalized_shape=(2,)`` 报
    ``Given normalized_shape=[2], expected input with shape [*, 2]``；
    weight/bias 形状必须与 normalized_shape 一致。此前组合实现会静默
    按末维归一化，现按原生语义显式拒绝（issue #72 复审第 1 点）。
    """
    ns = tuple(int(x) for x in normalized_shape)
    if len(ns) == 0:
        raise RuntimeError(f"{op}: normalized_shape must be non-empty")
    if input.dim() < len(ns) or tuple(input.shape[-len(ns):]) != ns:
        raise RuntimeError(
            f"Given normalized_shape={list(ns)}, expected input with shape "
            f"[*, {', '.join(str(x) for x in ns)}], but got input of size"
            f"{list(input.shape)}")
    for name, value in (("weight", weight), ("bias", bias)):
        if value is not None and tuple(value.shape) != ns:
            raise RuntimeError(
                f"{op}: expected {name} with shape {list(ns)}, but got "
                f"{list(value.shape)}")
    return ns


def layer_norm_stats(input: torch.Tensor, normalized_shape, weight, bias,
                     eps: float):
    """返回 (out, mean, rstd)；统计量 fp32（torch_npu 原生同口径）。"""
    validate("layer_norm", [("input", input), ("weight", weight),
                            ("bias", bias)])
    _validate_normalized_shape("layer_norm", input, normalized_shape,
                               weight, bias)
    dims = _ln_dims(input, normalized_shape)
    xf = input.float()
    mean = xf.mean(dims, keepdim=True)
    var = (xf - mean).pow(2).mean(dims, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    y = (xf - mean) * rstd
    if weight is not None:
        y = y * weight.float()
    if bias is not None:
        y = y + bias.float()
    return y.to(input.dtype), mean, rstd


def layer_norm(input: torch.Tensor, normalized_shape, weight=None,
               bias=None, eps: float = 1e-5, cudnn_enable: bool = False):
    return layer_norm_stats(input, normalized_shape, weight, bias, eps)[0]


def native_layer_norm(input: torch.Tensor, normalized_shape, weight, bias,
                      eps: float):
    """aten::native_layer_norm 三返回值；mean/rstd 形状为广播统计形状。"""
    out, mean, rstd = layer_norm_stats(
        input, normalized_shape, weight, bias, eps)
    stats_shape = (list(input.shape[:input.dim() - len(normalized_shape)])
                   + [1] * len(normalized_shape))
    return out, mean.reshape(stats_shape), rstd.reshape(stats_shape)


# ── softmax 家族 ────────────────────────────────────────────────────────

def _validate_softmax_dim(x: torch.Tensor, dim: int) -> None:
    """dim 校验（原生 SoftMax.cpp 口径；在空输入快捷路径之前执行）。"""
    ndim = x.dim()
    if ndim == 0:
        if dim not in (0, -1):
            raise IndexError(
                "Dimension out of range (expected to be in range of "
                "[-1, 0], but got %d)" % dim)
        return
    if dim < -ndim or dim >= ndim:
        raise IndexError(
            "Dimension out of range (expected to be in range of "
            "[%d, %d], but got %d)" % (-ndim, ndim - 1, dim))


def _softmax_compose(x: torch.Tensor, dim: int, output_dtype):
    """数值稳定的 softmax 组合，**始终 fp32 归约**后按约定 cast。

    复审 #72 第 1 点: 半精度下若用 fp16 域归约，长维（如 65,536 个零）
    的 ``exp`` 和会溢出到 inf（或超出 fp16 表示）导致输出全零；
    ``(2,0)`` 空维上 ``max`` 会抛错。原生 ``_softmax`` 内部用 fp32
    累加、最后 cast，故本实现对齐：空维直接返回空张量；非 fp32 输入
    统一升 fp32 计算，再按 ``output_dtype``（half_to_float/dtype 参数）
    返回。

    标量（0 维）按**长度一**参与同一 fp32 归约、再恢复标量形状：有限标量
    softmax 恒为 1；NaN/±Inf 按浮点传播（原生 ATen 同为 NaN）——不得用
    ``ones_like`` 特判掩盖异常输入（复审 #72 第 4 轮）。空张量先校验 dim
    （非法 dim 报越界，合法空维返回空张量）。显式 dtype 的“先转 dtype
    再归约 + 输出 dtype 白名单校验”在 ``softmax()`` 调用方完成。
    """
    _validate_softmax_dim(x, dim)
    scalar = x.dim() == 0
    work = x.reshape(1) if scalar else x
    if work.numel() == 0 or work.shape[dim if not scalar else 0] == 0:
        return torch.empty_like(x, dtype=output_dtype)
    xf = work.float()
    reduce_dim = 0 if scalar else dim
    m = xf.max(reduce_dim, keepdim=True).values
    e = torch.exp(xf - m)
    out = e / e.sum(reduce_dim, keepdim=True)
    if scalar:
        out = out.reshape(())
    return out.to(output_dtype)


_SOFTMAX_OUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def softmax(self: torch.Tensor, dim: int, dtype=None) -> torch.Tensor:
    """aten::softmax.int —— dtype 参数语义与原生一致。

    显式 dtype 时**先把输入 cast 到该 dtype**，再升 FP32 归约、最后
    返回该 dtype（原生 SoftMax.cpp 口径）。复审 #72 反例：fp32
    ``[10000., 10001.]`` + dtype=fp16 原生先量化成两个 10000 →
    ``[0.5, 0.5]``；若先归约再 cast 会得到 ``[0.269, 0.731]``。

    输出 dtype 仅支持 fp16/bf16/fp32（本后端声明范围）；int64/bool 等
    显式报错（原生 ATen 为 NotImplementedError，复审 #72 第 4 轮要求
    在转换前显式拒绝）。
    """
    validate("softmax", [("self", self)])
    if dtype is not None:
        if dtype not in _SOFTMAX_OUT_DTYPES:
            raise RuntimeError(
                f"softmax(): dtype={dtype} 不在本 Ascend 后端支持列表 "
                f"{[str(d) for d in _SOFTMAX_OUT_DTYPES]} 内（原生 ATen 对"
                " Long/Bool 等为 NotImplementedError；转换前显式拒绝）")
        return _softmax_compose(self.to(dtype), dim, dtype)
    if self.dtype in (torch.float16, torch.bfloat16):
        out = _softmax_compose(self, dim, torch.float32)
        return out.to(self.dtype)
    return _softmax_compose(self, dim, self.dtype)


def softmax_private(self: torch.Tensor, dim: int,
                    half_to_float: bool = False) -> torch.Tensor:
    """aten::_softmax —— half_to_float=True 时半精度输入输出 fp32。"""
    validate("_softmax", [("self", self)])
    if half_to_float and self.dtype in (torch.float16, torch.bfloat16):
        return _softmax_compose(self, dim, torch.float32)
    return _softmax_compose(self, dim, self.dtype)


# ── gelu ────────────────────────────────────────────────────────────────

def _gelu_torch_fwd(x: torch.Tensor, approximate: str) -> torch.Tensor:
    xf = x.float()
    if approximate == "none":
        return (0.5 * xf * (1.0 + torch.erf(xf / math.sqrt(2.0)))).to(x.dtype)
    if approximate == "tanh":
        inner = 0.7978845608028654 * (xf + 0.044715 * xf * xf * xf)
        return (0.5 * xf * (1.0 + torch.tanh(inner))).to(x.dtype)
    raise ValueError(f"approximate must be 'none' or 'tanh', got {approximate!r}")


def _gelu_torch_bwd(g: torch.Tensor, x: torch.Tensor,
                    approximate: str) -> torch.Tensor:
    xf = x.float()
    gf = g.float()
    if approximate == "none":
        cdf = 0.5 * (1.0 + torch.erf(xf / math.sqrt(2.0)))
        pdf = torch.exp(-0.5 * xf * xf) * 0.3989422804014327
        return (gf * (cdf + xf * pdf)).to(x.dtype)
    if approximate == "tanh":
        inner = 0.7978845608028654 * (xf + 0.044715 * xf * xf * xf)
        t = torch.tanh(inner)
        dt = 1.0 - t * t
        d_softplus = 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * xf * xf)
        return (gf * (0.5 * (1.0 + t) + 0.5 * xf * dt * d_softplus)).to(x.dtype)
    raise ValueError(f"approximate must be 'none' or 'tanh', got {approximate!r}")


def _flaggems_kernels():
    """惰性取 FlagGems 已修复的 gelu 前/反向（缺席返回 None）。"""
    try:
        from flag_gems.ops.gelu import gelu as fwd, gelu_backward as bwd
        return fwd, bwd
    except Exception:  # noqa: BLE001
        return None, None


def gelu(self: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    """aten::gelu 前向: 默认复用 FlagGems（CANN pow 修复后）实现。"""
    validate("gelu", [("self", self)])
    fwd, _ = _flaggems_kernels()
    if fwd is not None:
        # FlagGems pointwise 包装不保证非连续输入语义 → 先 contiguous
        # （逐元素值不变, 与 thead triton_level 同款处理）
        return fwd(self.contiguous(), approximate=approximate)
    return _gelu_torch_fwd(self, approximate)


def gelu_backward(grad: torch.Tensor, self: torch.Tensor,
                  approximate: str = "none") -> torch.Tensor:
    validate("gelu_backward", [("grad", grad), ("self", self)])
    _, bwd = _flaggems_kernels()
    if bwd is not None:
        return bwd(grad.contiguous(), self.contiguous(),
                   approximate=approximate)
    return _gelu_torch_bwd(grad, self, approximate)


def gelu_torch(self: torch.Tensor, approximate: str = "none") -> torch.Tensor:
    """纯 torch 组合路径（flag_gems 缺席/对照用；无 int 指数 pow 写法）。"""
    validate("gelu", [("self", self)])
    return _gelu_torch_fwd(self, approximate)


def gelu_backward_torch(grad: torch.Tensor, self: torch.Tensor,
                        approximate: str = "none") -> torch.Tensor:
    validate("gelu_backward", [("grad", grad), ("self", self)])
    return _gelu_torch_bwd(grad, self, approximate)
