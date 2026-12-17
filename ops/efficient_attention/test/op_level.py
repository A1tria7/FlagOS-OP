# op 层验证: A1 注册六返回值入口 → 双键拦截 → 精度不变形 + 调度路径记录。
from __future__ import annotations

import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OP_DIR))
sys.path.insert(0, str(OP_DIR.parent.parent))


def run(profile):
    import torch

    import register as reg
    from kernel.ascend910 import efficient_attention_forward

    dev = profile.torch_device
    reg.CALL_COUNT["_efficient_attention_forward"] = 0
    _CALLS = {"n": 0}
    lib = reg.register_a1(profile.dispatch_key, counter=_CALLS)
    assert lib is not None

    B, S, H, D = 2, 32, 4, 16
    q = torch.randn(B, S, H, D, device=dev, dtype=torch.float16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    before = reg.CALL_COUNT["_efficient_attention_forward"]
    r = torch.ops.aten._efficient_attention_forward.default(
        q, k, v, None, None, None, None, None, 0.0, 0, True)
    hits = reg.CALL_COUNT["_efficient_attention_forward"] - before
    assert hits >= 1, "注册后直调未被拦截"
    assert _CALLS["n"] >= 1
    assert len(r) == 6, "六返回值契约"
    out, lse, seed, offset, mq, mk = r
    assert int(mq) == S and int(mk) == S
    assert lse.dtype == torch.float32
    # 与注册前（原生不可用）对照: 注册前调用报 NotImplementedError
    # ——调度路径记录（复审 #73: 原生 CPU fallback 缺口 → A1 组合实现）
    # no_grad / inference_mode 双口径
    with torch.no_grad():
        before2 = reg.CALL_COUNT["_efficient_attention_forward"]
        r2 = torch.ops.aten._efficient_attention_forward.default(
            q, k, v, None, None, None, None, None, 0.0, 0, True)
        hits2 = reg.CALL_COUNT["_efficient_attention_forward"] - before2
    assert hits2 >= 1, "no_grad 未命中（双键 AutogradPrivateUse1）"
    with torch.inference_mode():
        before3 = reg.CALL_COUNT["_efficient_attention_forward"]
        r3 = torch.ops.aten._efficient_attention_forward.default(
            q, k, v, None, None, None, None, None, 0.0, 0, True)
        hits3 = reg.CALL_COUNT["_efficient_attention_forward"] - before3
    assert hits3 >= 1, "inference_mode 未命中（基键 PrivateUse1）"
    return {"ok": True,
            "registered": ("aten::_efficient_attention_forward@"
                           "AutogradPrivateUse1+PrivateUse1"),
            "intercepted_calls": reg.CALL_COUNT["_efficient_attention_forward"],
            "dispatch_path": ("A1 双键 → kernel/ascend910 组装 → "
                              "flag_gems _scaled_dot_product_efficient_attention"),
            "inference_hits": hits3,
            "returns": len(r3)}


if __name__ == "__main__":
    from _profile import load_profile
    print(run(load_profile(sys.argv[1] if len(sys.argv) > 1
                           else "ascend910")))
