"""P800 (Kunlunxin XMLIR) linear backend — native 委托（复用路线）。

台账结论（issue #64; probes/p800_dense_sparse_probe.py 真机取证, 物理 XPU2,
2026-11-29; 原始 JSON 的 `linear_native` 项）:

- ``aten::linear`` 原生可用: 组合分解 → 厂商 ``addmm`` / ``mm``
  （fp16 rel 3.8e-4 / bf16 3.8e-3 / fp32 3.8e-7, 含梯度; 2D/3D × bias、
  非连续输入、1D 输入、1D weight 全部真机验证）。
- **真实落点平台事实**: 本栈 ``torch.nn.functional.linear`` 被 torch_xmlir
  替换为 ``torch_xmlir.nn.linear.linear``（默认 hydrax 融合路径）,
  ``aten::linear`` 仅直调 ``torch.ops.aten.linear`` 命中——A1 注册在真实
  F.linear/nn.Linear 路径上为零命中（C2 按 routing boundary 记录）。

- 生产路径**委托原生**（redispatch 键口径见 PLATFORM.md）: redispatch 到**后端键 CUDA** → 组合分解 → 厂商 addmm/mm。
"""
from __future__ import annotations

import importlib.util

import torch

PLATFORM = "p800-kunlunxin"
_OP = "linear"   # 绑定校验错误信息引用（审阅 2026-12-03 第 1 点: {"title"} 曾为未定义名 → NameError）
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
            "（见 ops/linear/PLATFORM.md）")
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


def linear(input: torch.Tensor, weight: torch.Tensor,
           bias: torch.Tensor | None = None) -> torch.Tensor:
    """P800 生产实现: 委托原生 ``aten::linear``（后端键 CUDA redispatch,
    组合分解下探厂商 addmm/mm; 与直调逐位一致）。"""
    _validate([("input", input), ("weight", weight), ("bias", bias)])
    keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
    return torch.ops.aten.linear.default.redispatch(keyset, input, weight, bias)


# ── P800 基键直调（与 thead-ppu 同构移植, 审阅 2026-12-03 第 1 点:
#    直调入口须跟随选中的后端; _validate 调用已适配 p800 签名）──

def linear_p800_direct(input: torch.Tensor, weight: torch.Tensor,
                      bias: torch.Tensor | None = None) -> torch.Tensor:
    """【P800 移植】与 thead-ppu 同构（审阅 2026-12-03 第 1 点: 直调入口跟随选中的后端）。\n    CUDA **基键**直调（C2 注入口径, PR #59 遗留任务: inference_mode
    下 AutogradCUDA 零命中 → 真实 vLLM C2 需要基键注册; 而基键注册后
    ``linear_ppu`` 的同名 CUDA redispatch 会重入自身（RecursionError
    实证, thead-ppu-c2 栈 2026-11-28 复现）→ 本函数绕开 aten::linear,
    按 ATen LinearAlgebra 复刻原生分解（thead-ppu-c2 torch 2.11.0
    真机逐位一致实证, 卡10）:

    - 常规形态（input 末维 == weight.size(1)）: reshape 2D + ``addmm``
      （有 bias）/ ``mm``（无 bias）→ reshape 回——与原生逐位一致;
    - weight 1D: 原生即矩阵乘向量（``dot``（1D 输入）/ ``mv``（2D 输入）/
      ND 输入经 ``matmul`` 折叠 mv——族路由 matmul）; 带 bias 原生报
      "mat2 must be a matrix"（与原生同一报错口径, 见加 bias 前置校验）;
    - input 0 维: 与原生同报错（"both arguments to linear need to be
      at least 1D"）;
    - 零特征维（K=0）: 显式计算折叠行数（``reshape(-1, 0)`` 的 -1 推断
      在空张量上有歧义——评审 2026-11-30 实证）; 空积 + bias = bias 广播,
      与原生逐位一致;
    - 末维不匹配: 原生走 ``matmul(input, weight.t())``（+bias）——同
      进程若亦注册 ops.matmul（C2 全量注册即如此）, 该组合自然路由到
      matmul 基键直调（族行为, 计数同落入 matmul）。
    """
    _validate([("input", input), ("weight", weight), ("bias", bias)])
    return _linear_route(input, weight, bias)

def _linear_route(input: torch.Tensor, weight: torch.Tensor,
                  bias: torch.Tensor | None = None) -> torch.Tensor:
    """【P800 移植】与 thead-ppu 同构（审阅 2026-12-03 第 1 点: 直调入口跟随选中的后端）。\n    linear 的内核分解（纯函数, 无设备校验——CPU 单测逐位对拍
    torch.nn.functional.linear; 形态语义 thead-ppu-c2 真机实证）。"""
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
        # ND≥3 × 向量: 原生经 matmul 的折叠 mv（评审 2026-11-30 回归
        # (2,3,4)@(4,): mv 只接受矩阵——ND 走 matmul 族路由）
        return torch.matmul(input, weight)
    if input.shape[-1] == weight.shape[1]:
        # 折叠行数 = 输入前导维乘积（PyTorch 2.11 Linear.cpp 同款; 对
        # K=0 与 N=0——零输出特征（weight (0,4) → 输出 (2,0)）——均无
        # -1/除零歧义, 评审 2026-11-30 第二轮第 1 点）
        rows = 1
        for s in input.shape[:-1]:
            rows *= s
        input_2d = input.reshape(rows, input.shape[-1])
        out_2d = torch.addmm(bias, input_2d, weight.t()) \
            if bias is not None else torch.mm(input_2d, weight.t())
        return out_2d.reshape(input.shape[:-1] + (weight.shape[0],))
    out = torch.matmul(input, weight.t())
    if bias is not None:
        out = torch.add(bias, out)
    return out
