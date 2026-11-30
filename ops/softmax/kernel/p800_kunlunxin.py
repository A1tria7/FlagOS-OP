"""P800 (Kunlunxin XMLIR) softmax backend — native 委托（复用路线）。

台账结论（issue #64; probes/p800_dense_sparse_probe.py 真机取证, 物理 XPU2,
2026-11-29; 原始 JSON 的 `softmax_native` 项）:

- ``aten::softmax`` 原生可用: 组合分解 → 厂商 ``_softmax``
  （fp16 rel 2.4e-4 / bf16 2.0e-3 / fp32 3.6e-7; 负 dim / dim0 / 3D 中间维 /
  尾块 3072/5000/5120 / dtype=fp32 转换 / NaN·(-inf)·大 logits 边界 /
  反向 全部真机验证）。
- 重载集: ``int / Dimname / int_out``（无 int_dtype）——注册按
  ``softmax.int`` 绑定（F.softmax 的实际路由落点）。
- 安装版 FlagGems 的 ``_softmax`` kernel 在 (32,3072) fp16 上 **kernel
  exception（status 719）**——不可路由, 生产路径委托原生。

- 生产路径**委托原生**（redispatch 键口径见 PLATFORM.md）: redispatch 到**后端键 CUDA** 的 ``softmax.int`` 组合（dtype 语义由组合处理）→ 厂商 _softmax。
"""
from __future__ import annotations

import importlib.util

import torch

PLATFORM = "p800-kunlunxin"
_OP = "softmax"   # 绑定校验错误信息引用（审阅 2026-12-03 第 1 点: {"title"} 曾为未定义名 → NameError）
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
            "（见 ops/softmax/PLATFORM.md）")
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


def softmax(self: torch.Tensor, dim: int = -1,
            dtype: torch.dtype | None = None) -> torch.Tensor:
    """P800 生产实现: 委托原生 ``aten::softmax.int`` 重载（后端键 CUDA
    redispatch; dtype 转换语义由组合分解处理, 真机 rel 2.5e-7）。"""
    _validate([("self", self)])
    keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
    return torch.ops.aten.softmax.int.redispatch(keyset, self, dim, dtype)


# ── P800 基键直调（与 thead-ppu 同构移植, 审阅 2026-12-03 第 1 点:
#    直调入口须跟随选中的后端; _validate 调用已适配 p800 签名）──

def softmax_p800_direct(self: torch.Tensor, dim: int = -1,
                       dtype=None) -> torch.Tensor:
    """【P800 移植】与 thead-ppu 同构（审阅 2026-12-03 第 1 点: 直调入口跟随选中的后端）。\n    CUDA **基键**直调（C2 注入口径——基键注册后同名 redispatch 重入
    自身, 必须绕开 aten::softmax）。按原生 SoftMax.cpp 组合复刻: fp16
    输入 + dtype=fp32（CUDA 兼容栈）走 h2f; 其余 dtype 情形**先转再算**
    （CPU/PPU 真机逐位一致实证 2026-11-28; 「先算再转」与原生分化
    max|diff|≈1.3e-4, 不可用）。原生 softmax 即 _softmax 包装（成对委托,
    逐位一致实证）; 本实现显式走 ``_softmax.out``——同进程若亦注册
    ops._softmax（C2 全量注册即如此）, 该调用落入其 ``.out`` 基键直调
    （族行为: engine → aten::softmax（注入）→ _softmax.out（注入）→
    厂商 kernel, 双 ATen 入口同链路消费, 命中分别计数）。"""
    _validate([("self", self)])
    if dtype is not None and dtype != self.dtype:
        if dtype is torch.float32 and self.dtype is torch.float16:
            src, h2f = self, True    # 原生 CUDA 组合的 h2f 分支
        else:
            src, h2f = self.to(dtype), False
    else:
        src, h2f = self, False
    out_dtype = torch.float32 if h2f else src.dtype
    out = torch.empty(src.shape, dtype=out_dtype, device=src.device)
    torch.ops.aten._softmax.out(src, dim, h2f, out=out)
    return out
