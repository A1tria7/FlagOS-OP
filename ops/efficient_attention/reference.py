# efficient_attention 语义参考实现——判卷标准（CPU fp64 独立高精度）。
#
# 语义（aten::_efficient_attention_forward 六返回值契约, PyTorch 2.10;
# 本目录适配范围: 同形稠密 BSHD、无 bias、dropout_p=0）:
#   - 输入按调用方契约是 BSHD (B,S,H,D)；参考计算在 BHSD 域:
#     S = (Q·Kᵀ) * scale（scale 缺省 D**-0.5）；
#     causal（custom_mask_type 1/2, SQ==SK）: 下三角掩码（j <= i）；
#     LSE = logsumexp(S, dim=-1)（自然对数，(B,H,S)）；
#     out = P·V，P = softmax(S)。
#   - 梯度: dX 由 autograd（对 fp64 out 以全 1 grad_outputs 求导，
#     与 gen_golden 口径一致）。
# 不依赖任何注册/分发（纯函数，CPU 执行）。
from __future__ import annotations

import torch


def efficient_attention_reference(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
        causal: bool = False, scale: float | None = None):
    """稠密自注意力的 fp64 CPU 参考（BHSD 域计算）。

    输入: BSHD (B,S,H,D)（与低层 ATen 入口契约一致），任意设备/dtype
    （内部搬运到 CPU fp64 梯度叶；`torch.no_grad()` 上下文内调用亦可——
    叶子构造在 enable_grad 中完成）；
    返回 (out, lse, dq, dk, dv)——out 为 BSHD、lse 为 (B,H,S) fp64、
    dq/dk/dv 为 BSHD fp64（grad_outputs=ones 口径）。
    """
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        raise ValueError("efficient_attention_reference expects 4D BSHD")
    with torch.enable_grad():
        # CPU fp64 梯度叶（直接 requires_grad_ 原输入会沿用原设备并
        # 舍弃 fp64 输入低位; 复审 #83 接口细节）；计算与求导整体在
        # enable_grad 中（no_grad 调用方亦可）
        q = (query.detach().transpose(1, 2).to("cpu").double()
             .requires_grad_(True))
        k = (key.detach().transpose(1, 2).to("cpu").double()
             .requires_grad_(True))
        v = (value.detach().transpose(1, 2).to("cpu").double()
             .requires_grad_(True))
        s = scale if scale is not None else q.shape[-1] ** -0.5
        scores = torch.einsum("bhid,bhjd->bhij", q, k) * s
        if causal:
            sq, sk = scores.shape[-2:]
            i = torch.arange(sq)[:, None]
            j = torch.arange(sk)[None, :]
            scores = scores.masked_fill(j > i + (sk - sq), float("-inf"))
        lse = torch.logsumexp(scores, -1)
        p = torch.softmax(scores, -1)
        out = torch.einsum("bhij,bhjd->bhid", p, v)
        dq, dk, dv = torch.autograd.grad(out, (q, k, v),
                                         torch.ones_like(out))
    out_bshd = out.transpose(1, 2)
    dq_bshd = dq.transpose(1, 2)
    dk_bshd = dk.transpose(1, 2)
    dv_bshd = dv.transpose(1, 2)
    return (out_bshd, lse, dq_bshd, dk_bshd, dv_bshd)
