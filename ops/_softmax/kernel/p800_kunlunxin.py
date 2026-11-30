"""P800 (Kunlunxin XMLIR) _softmax backend — native 委托（复用路线）。

台账结论（issue #64; probes/p800_dense_sparse_probe.py 真机取证, 物理 XPU2,
2026-11-29; 原始 JSON 的 `softmax_private_native` 项）:

- ``aten::_softmax`` 原生可用（XMLIR 厂商 kernel）:
  fp16 rel 2.4e-4 / bf16 2.0e-3 / fp32 3.6e-7; 反向
  ``_softmax_backward_data`` 原生可用（真机梯度对拍通过）。
- ``half_to_float=True`` 对 fp16/bf16/fp32 输入**均原生可用**（输出 fp32,
  rel ≤ 2.6e-7）——与 thead-ppu「仅 Half」的平台边界不同（两平台差异如实
  登记, 本后端直接透传）。

- 生产路径**委托原生**（redispatch 键口径见 PLATFORM.md）: redispatch 到**后端键 CUDA** → XMLIR 厂商 kernel（本算子注册在 AutogradCUDA, 不占 CUDA 键）。
"""
from __future__ import annotations

import importlib.util

import torch

PLATFORM = "p800-kunlunxin"
_OP = "_softmax"   # 绑定校验错误信息引用（审阅 2026-12-03 第 1 点: {"title"} 曾为未定义名 → NameError）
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
            "（见 ops/_softmax/PLATFORM.md）")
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


def _softmax(self: torch.Tensor, dim: int = -1,
             half_to_float: bool = False) -> torch.Tensor:
    """P800 生产实现: 委托原生 ``aten::_softmax``（h2f 三 dtype 透传）。"""
    _validate([("self", self)])
    keyset = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
    return torch.ops.aten._softmax.default.redispatch(keyset, self, dim,
                                                      half_to_float)


# ── P800 基键直调（与 thead-ppu 同构移植, 审阅 2026-12-03 第 1 点:
#    直调入口须跟随选中的后端; _validate 调用已适配 p800 签名）──

def _softmax_p800_direct_out(self: torch.Tensor, dim: int,
                            half_to_float: bool, out: torch.Tensor):
    """【P800 移植】与 thead-ppu 同构（审阅 2026-12-03 第 1 点: 直调入口跟随选中的后端）。\n    CUDA **基键**直调 impl——绑定 ``_softmax.out`` 重载（C2 注入口径,
    与 native_layer_norm.out 同款: ``.default`` 无法经 Library.impl 单独
    绑定, 裸名绑定又会连 ``.default`` 一并拦截致回环——故只绑 ``.out``,
    ``.default`` 保持原生消费）。

    本 impl 借道原生 ``_softmax.default``（未绑定 → 厂商 kernel, h2f
    路径同原生; 逐位一致）后写回 out。成对消费计数: ``ops.softmax`` 基键
    直调显式走 ``.out``（真机链路: engine → aten::softmax（注入）→
    _softmax.out（注入）→ 厂商 kernel, 命中分别计数）。"""
    _validate([("self", self)])
    res = torch.ops.aten._softmax.default(self, dim, half_to_float)
    # 原生 .out 语义: 预分配 out 形状不符时自动调整（审阅 2026-12-03
    # 第 3 点: (2,3) 输入 + torch.empty(0) 输出此前 copy_ 报尺寸错）
    out.resize_(res.shape).copy_(res)
    return out
