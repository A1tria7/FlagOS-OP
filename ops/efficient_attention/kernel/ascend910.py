"""Ascend 910 `_efficient_attention_forward` 六返回值适配（issue #73）。

台账结论（复审 #73，12/10）:
  - 主入口 ``aten::_efficient_attention_forward`` 在 torch_npu 2.10 /
    CANN 9.0 无 NPU kernel（CPU fallback → NotImplementedError），本机
    FlagGems 5.3.5 也未注册该六返回值入口；
  - 已通过 output / 有效区 LSE 对拍的底层是 FlagGems 的
    ``aten::_scaled_dot_product_efficient_attention``（fp16/bf16/fp32，
    四返回值，BHSD；真机 rel: output ≤2.3e-4（fp16）/ LSE ~1e-7）；
  - 本适配按 PyTorch 2.10 契约组装**六返回值**:
    (output, logsumexp, philox_seed, philox_offset,
     max_seqlen_batch_q, max_seqlen_batch_k)；
  - 范围（如实登记）: 稠密 BSHD 输入、dropout_p=0、无 cu_seqlens/
    seqlen_k/window（packed/变长与 window 显式报错）;
    custom_mask_type 0/1（1=causal, SQ==SK 时与 2 等价），
    SQ≠SK 且 custom_mask_type=2 显式报错（bottom-right 对齐语义）；
  - head_dim < 16 时零填充到 16 再送入底层，对外形状不变（issue #86）:
    FlagGems ``_attn_fwd`` 以 next_power_of_2(head_dim) 作 head 块并要求
    不小于最小 BLOCK_N=16，head_dim <= 8 时编译期断言失败; 缺省 scale
    仍按原始 head_dim 计算并显式下传（底层缺省值取填充后的 q.shape[-1]）。

调度路径: A1 注册 AutogradPrivateUse1 + PrivateUse1 双键 → 本实现 →
``aten::_scaled_dot_product_efficient_attention``（FlagGems 函数直调,
不依赖 flag_gems.enable()）→ CANN/Triton-Ascend fused kernel。
"""
from __future__ import annotations

import math

import torch

PLATFORM = "ascend910"
SUPPORTED_DEVICE_TYPES = ("npu",)
SUPPORTED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_MIN_HEAD_DIM = 16
_HAS_FLAGGEMS = None


def _pad_head_dim(t):
    """BHSD 张量最后一维零填充到 _MIN_HEAD_DIM；已不小于时原样返回。"""
    pad = _MIN_HEAD_DIM - t.shape[-1]
    return t if pad <= 0 else torch.nn.functional.pad(t, (0, pad))


def has_flaggems() -> bool:
    global _HAS_FLAGGEMS
    if _HAS_FLAGGEMS is None:
        try:
            from flag_gems.ops import (  # noqa: F401
                _scaled_dot_product_efficient_attention)
            _HAS_FLAGGEMS = True
        except Exception:  # noqa: BLE001
            _HAS_FLAGGEMS = False
    return _HAS_FLAGGEMS


def _validate(query, key, value, bias, dropout_p, custom_mask_type):
    if bias is not None:
        # 本交付只覆盖无 bias 路径（FlagGems 底层的 bias 布局/对齐语义
        # 未在 910C 验收）——显式拒绝而非静默接收（复审 #81 第 1 点）
        raise NotImplementedError(
            "efficient_attention: attn_bias 未适配（本交付覆盖无 bias "
            "路径；bias 需另行验收形状/步长/对齐语义）")
    for name, t in (("query", query), ("key", key), ("value", value)):
        if t.device.type not in SUPPORTED_DEVICE_TYPES:
            raise RuntimeError(
                f"efficient_attention 是 PLATFORM={PLATFORM!r} 绑定实现，"
                f"{name} 在 {t.device!r}（非 Ascend NPU）")
        if t.dtype not in SUPPORTED_DTYPES:
            raise RuntimeError(
                f"efficient_attention 不支持 {name}.dtype={t.dtype}；"
                f"支持: {[str(d) for d in SUPPORTED_DTYPES]}")
        if t.dim() != 4:
            raise RuntimeError(
                f"efficient_attention 仅支持 4D BSHD 输入，{name} 为 "
                f"{t.dim()}D")
    if dropout_p != 0.0:
        raise NotImplementedError(
            "efficient_attention: dropout_p>0 未适配（本交付范围 "
            "dropout_p=0；FlagGems 底层 dropout 语义待评估）")
    if query.shape != key.shape or query.shape != value.shape:
        # SQ≠SK/GQA 依赖底层支持范围, 先显式拒绝（与已测配置一致）
        raise NotImplementedError(
            "efficient_attention: SQ≠SK / GQA 未适配（本交付覆盖 "
            "self-attention 同 shape BSHD）")
    sq, sk = query.shape[1], key.shape[1]
    if custom_mask_type not in (0, 1, 2):
        raise ValueError(f"custom_mask_type={custom_mask_type} 不合法")
    if sq != sk and custom_mask_type == 2:
        raise NotImplementedError(
            "efficient_attention: SQ≠SK 的 bottom-right(causal 对齐) "
            "未适配；SQ==SK 时 type=1/2 等价")


def _fg_eff():
    from flag_gems.ops._scaled_dot_product_efficient_attention import (
        _scaled_dot_product_efficient_attention)
    return _scaled_dot_product_efficient_attention


def _fg_eff_backward():
    from flag_gems.ops.flash_attention_backward import (
        scaled_dot_product_efficient_attention_backward)
    return scaled_dot_product_efficient_attention_backward


class _EffAttnFn(torch.autograd.Function):
    """六返回值入口的自定义正反向（BHSD 域, 底层 FlagGems）。

    apply 返回 (out, lse, philox_seed, philox_offset) 四元组；辅助张量
    lse/philox 以 ``ctx.mark_non_differentiable`` 标记（上游梯度契约:
    仅 output 可微, 引擎不向其传梯度）；反向所需量经 save_for_backward
    保存。每次调用自持数据, 训练/推理交错安全（复审 #82→#81 第 1 点）。
    """

    @staticmethod
    def forward(ctx, query_bhsd, key_bhsd, value_bhsd, bias_b, dropout_p,
                custom_mask_type, compute_log_sumexp, scale):
        _validate(query_bhsd, key_bhsd, value_bhsd, bias_b, dropout_p,
                  custom_mask_type)
        is_causal = custom_mask_type in (1, 2)
        out, lse, seed, offset = _fg_eff()(
            query_bhsd, key_bhsd, value_bhsd, bias_b,
            bool(compute_log_sumexp), float(dropout_p), bool(is_causal),
            scale=scale)
        ctx.save_for_backward(query_bhsd, key_bhsd, value_bhsd, bias_b,
                              out, lse, seed, offset)
        ctx.dropout_p = float(dropout_p)
        ctx.custom_mask_type = int(custom_mask_type)
        ctx.scale = scale
        if not compute_log_sumexp:
            # 上游契约: 不算 LSE 时返回 (B,H,0) 空张量
            b, h = out.shape[0], out.shape[1]
            lse = torch.empty((b, h, 0), dtype=torch.float32,
                              device=out.device)
        ctx.mark_non_differentiable(lse, seed, offset)
        return out, lse, seed, offset

    @staticmethod
    def backward(ctx, grad_out, g_lse=None, g_seed=None, g_offset=None):
        # mark_non_differentiable 的辅助输出不接收梯度
        q, k, v, bias, out, lse, seed, offset = ctx.saved_tensors
        need = (ctx.needs_input_grad[0], ctx.needs_input_grad[1],
                ctx.needs_input_grad[2], False)
        # FlagGems backward dense 分支契约: 全 BHSD + LSE (B,H,Sq)
        dq, dk, dv, dbias = _fg_eff_backward()(
            grad_out.contiguous(), q, k, v, bias, out, lse, seed,
            offset, ctx.dropout_p, need,
            is_causal=ctx.custom_mask_type in (1, 2), scale=ctx.scale)
        return (dq, dk, dv, dbias, None, None, None, None)


def efficient_attention_forward(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
        bias: torch.Tensor | None, cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k, dropout_p: float,
        custom_mask_type: int, compute_log_sumexp: bool = False, *,
        scale=None, seqlen_k=None, window_size=None):
    """六返回值契约的 Ascend 组装实现（稠密 BSHD, dropout=0）。

    head_dim < 16 的输入零填充到 16 后送入底层, 输出与梯度切回原宽度。
    scale 省略时按原始 head_dim 取 1/sqrt(head_dim) 并显式下传。
    """
    _validate(query, key, value, bias, dropout_p, custom_mask_type)
    if cu_seqlens_q is not None or cu_seqlens_k is not None:
        raise NotImplementedError(
            "efficient_attention: packed/varlen（cu_seqlens）未适配")
    if seqlen_k is not None:
        raise NotImplementedError("efficient_attention: seqlen_k 未适配")
    if window_size is not None:
        raise NotImplementedError("efficient_attention: window_size 未适配")

    # BSHD → BHSD（底层契约; PyTorch CUDA 低层入口收 BSHD, FlagGems 收 BHSD）
    qb = query.transpose(1, 2).contiguous()
    kb = key.transpose(1, 2).contiguous()
    vb = value.transpose(1, 2).contiguous()
    head_dim = qb.shape[-1]
    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)
    qb, kb, vb = (_pad_head_dim(t) for t in (qb, kb, vb))
    bias_b = None
    if bias is not None:
        # 底层收 BHSS 的 attn_bias；BSHD 调用方的 bias 约定为 (B,H,S,S)
        bias_b = bias

    is_causal = custom_mask_type in (1, 2)   # SQ==SK 时 1/2 等价
    if torch.is_grad_enabled() and (query.requires_grad or key.requires_grad
                                    or value.requires_grad
                                    or (bias is not None
                                        and bias.requires_grad)):
        out_b, lse, philox_seed, philox_offset = _EffAttnFn.apply(
            qb, kb, vb, bias_b, float(dropout_p), int(custom_mask_type),
            bool(compute_log_sumexp), scale)
    else:
        out_b, lse, philox_seed, philox_offset = _fg_eff()(
            qb, kb, vb, bias_b, bool(compute_log_sumexp), float(dropout_p),
            bool(is_causal), scale=scale)
    out_b = out_b[..., :head_dim]
    out = out_b.transpose(1, 2).contiguous()   # 回 BSHD
    # LSE 对外契约（训练/推理分支汇合后统一整理——复审 #81 三轮表 1）:
    # 开启 → (B,H,S) fp32；省略 → (B,H,0) 空张量（上游稠密契约）
    if not compute_log_sumexp:
        b, h = out_b.shape[0], out_b.shape[1]
        lse = torch.empty((b, h, 0), dtype=torch.float32,
                          device=out.device)
    max_q = int(query.shape[1])
    max_k = int(key.shape[1])
    return (out, lse, philox_seed, philox_offset, max_q, max_k)
