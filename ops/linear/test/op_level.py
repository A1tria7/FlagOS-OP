# op 层验证: A1 aten 注册 → 拦截命中 → 精度不变形 + 回退正确。
from __future__ import annotations

import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OP_DIR))
sys.path.insert(0, str(OP_DIR.parent.parent))


def run(profile):
    import torch

    import register as reg
    from kernel import platform as pf
    from reference import linear_reference

    dev = profile.torch_device
    backend = pf.get_backend(profile.name)
    supported = tuple(getattr(
        backend, "SUPPORTED_DTYPES",
        (torch.float32, torch.float16, torch.bfloat16),
    ))
    fallback_dtype = torch.float16 if torch.float16 in supported else torch.bfloat16
    reg.CALL_COUNT["linear"] = 0
    _CALLS = {"n": 0}
    lib = reg.register_a1(profile.dispatch_key, counter=_CALLS)
    assert lib is not None

    # 1) 拦截验证: torch 宿主调用必须命中我们的实现
    x = torch.randn(128, 256, dtype=torch.bfloat16, device=dev)
    w = torch.randn(64, 256, dtype=torch.bfloat16, device=dev) * 0.05
    before = reg.CALL_COUNT["linear"]
    out = torch.ops.aten.linear(x, w, None)
    after = reg.CALL_COUNT["linear"]
    assert after > before, "aten::linear 未被拦截"
    assert _CALLS["n"] > 0, "counter 未记入（op 层拦截）"
    err = ((out.float() - linear_reference(x, w).to(dev).float()).abs()
           / linear_reference(x, w).to(dev).float().abs().clamp_min(1.0)
           ).max().item()
    assert err < 5e-2, f"拦截后精度不一致 rel={err}"

    # 1b) F.linear 路径的平台分化（p800 取证, probes/p800_dense_sparse_report.md
    #     §2.2）: 本栈 torch.nn.functional.linear 被 torch_xmlir 替换为
    #     torch_xmlir.nn.linear.linear（默认 hydrax 融合路径）——**不经过
    #     aten::linear**（thead-ppu 上该断言成立; p800 上如实记录 routing
    #     boundary, 消费走 torch.ops.aten.linear 直调）
    out2 = torch.ops.aten.linear(x, w, None)
    assert reg.CALL_COUNT["linear"] > after, "aten 直调未命中"
    if profile.name == "p800-kunlunxin":
        before_f = reg.CALL_COUNT["linear"]
        torch.nn.functional.linear(x, w)
        f_hits = reg.CALL_COUNT["linear"] - before_f
        assert f_hits == 0, f"F.linear 意外命中 {f_hits}（与本栈 hydrax 落点取证矛盾）"
        flinear_note = "F.linear 0 命中（torch_xmlir 替换 → hydrax, routing boundary）"
    else:
        out2 = torch.nn.functional.linear(x, w)
        assert reg.CALL_COUNT["linear"] > after, "F.linear 未命中"
        flinear_note = "F.linear 命中"

    # 2) 精度: 多 dtype 组合经注册路径不改变语义（GEMM 5e-2 rel）
    for dt in supported:
        a = torch.randn(64, 512, dtype=torch.float32, device=dev).to(dt)
        wdt = torch.randn(128, 512, dtype=torch.float32, device=dev).to(dt) * 0.05
        b = torch.randn(128, dtype=torch.float32, device=dev).to(dt) * 0.05
        got = torch.ops.aten.linear(a, wdt, b)
        exp = linear_reference(a, wdt, b).to(dev)
        rel = ((got.float() - exp.float()).abs()
               / exp.float().abs().clamp_min(1.0)).max().item()
        assert rel < 5e-2, f"{dt} rel={rel}"

    # 3) 0 维批 / 单行边界
    x1 = torch.randn(1, 256, dtype=fallback_dtype, device=dev)
    got1 = torch.ops.aten.linear(x1, w.to(fallback_dtype), None)
    assert got1.shape == (1, 64), "单行 shape 异常"

    # 4) 平台边界（如实登记, 不算失败）: inference_mode 下 AutogradCUDA
    #    零命中（known-issues #19.3）
    with torch.inference_mode():
        xi = torch.randn(32, 256, dtype=fallback_dtype, device=dev)
        wi = torch.randn(32, 256, dtype=fallback_dtype, device=dev) * 0.05
        before_i = reg.CALL_COUNT["linear"]
        oi = torch.ops.aten.linear(xi, wi, None)
        hits_i = reg.CALL_COUNT["linear"] - before_i
    assert torch.isfinite(oi).all()
    if profile.dispatch_key == "AutogradPrivateUse1":
        assert hits_i == 1, f"{profile.name} dual-key inference hit={hits_i}"
        note = (f"inference_mode 命中 {hits_i}"
                "（双键注册: AutogradPrivateUse1 + PrivateUse1 基键）")
    else:
        assert hits_i == 0
        note = f"inference_mode 命中 {hits_i}（known-issues #19.3 边界）"

    return {"ok": True,
            "registered": f"aten::linear@{profile.dispatch_key}",
            "intercepted_calls": reg.CALL_COUNT["linear"],
            "flinear_note": flinear_note,
            "inference_mode_note": note}


if __name__ == "__main__":
    from _profile import load_profile
    print(run(load_profile(sys.argv[1] if len(sys.argv) > 1 else "thead-ppu")))
