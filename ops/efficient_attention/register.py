# 注册: 路线 A1（torch 算子替换 · aten 私有原语宿主）。
#
# 宿主绑定: torch.ops.aten._efficient_attention_forward（六返回值契约,
# PyTorch 2.10; issue #73 主入口适配）。Ascend 注册双键
# AutogradPrivateUse1（grad/no_grad）+ PrivateUse1（inference_mode）,
# 与稠密组交付同口径。
#
# 实现: kernel/ascend910.py 组装（底层 = FlagGems
# _scaled_dot_product_efficient_attention 四返回值 + max_seqlen/philox
# 契约组装）；无同键递归（底层调用不同算子名）。
from __future__ import annotations

import json
import os

import torch

CALL_COUNT = {"_efficient_attention_forward": 0}
_COUNT_BASE = os.environ.get("A1_EFF_ATTN_COUNT_FILE")
COUNT_FILE = f"{_COUNT_BASE}.{os.getpid()}" if _COUNT_BASE else None

_LIB = None
_KERNEL = None


def _bump() -> None:
    CALL_COUNT["_efficient_attention_forward"] = \
        CALL_COUNT.get("_efficient_attention_forward", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE) as f:
                counts = json.load(f)
        except (OSError, ValueError):
            pass
        counts["_efficient_attention_forward"] = \
            counts.get("_efficient_attention_forward", 0) + 1
        with open(COUNT_FILE, "w") as f:
            json.dump(counts, f)


try:
    from .kernel import ascend910 as _ascend
except ImportError:
    from kernel import ascend910 as _ascend


def _kernel_fn():
    return _ascend.efficient_attention_forward


def _probe_ok(backend) -> bool:
    return backend.has_flaggems() and backend.has_flaggems()


def efficient_attention_aten(query, key, value, bias, cu_seqlens_q,
                             cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                             dropout_p, custom_mask_type,
                             compute_log_sumexp=False, *, scale=None,
                             seqlen_k=None, window_size=None):
    _bump()
    return _kernel_fn()(query, key, value, bias, cu_seqlens_q, cu_seqlens_k,
                        max_seqlen_q, max_seqlen_k, dropout_p,
                        custom_mask_type, compute_log_sumexp, scale=scale,
                        seqlen_k=seqlen_k, window_size=window_size)


def register_a1(dispatch_key: str = "AutogradPrivateUse1",
                counter: dict | None = None,
                platform=None) -> torch.library.Library:
    """注册 _efficient_attention_forward 到 aten 双键（Library 必须持有引用）。"""
    global _LIB, _KERNEL
    if not _probe_ok(_ascend):
        raise RuntimeError(
            "efficient_attention register 需要 torch_npu + flag_gems "
            "（_scaled_dot_product_efficient_attention 底层）")
    _KERNEL = _ascend
    fn = efficient_attention_aten
    if counter is not None:
        def fn(*args, **kwargs):
            counter["n"] = counter.get("n", 0) + 1
            return efficient_attention_aten(*args, **kwargs)
    _LIB = torch.library.Library("aten", "IMPL")
    for key in ("AutogradPrivateUse1", "PrivateUse1"):
        _LIB.impl("_efficient_attention_forward", fn, key)
    return _LIB


register = register_a1
