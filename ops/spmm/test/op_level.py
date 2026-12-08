# op 层验证: aten::_sparse_mm 注册 → 拦截 → 精度/反向/边界 + 稠密 mm 不受扰。
from __future__ import annotations

import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OP_DIR))
sys.path.insert(0, str(OP_DIR.parent.parent))


def run(profile):
    import torch

    import register as reg
    from reference import spmm_reference

    dev = profile.torch_device

    # 非 CSR（COO）原生行为基线（注册前）——复审 #74 第 1 点:
    # 注册后回退必须保持原生结果/原生错误且不计数、不递归。
    coo_dense = torch.rand(8, 8, device=dev) * (
        torch.rand(8, 8, device=dev) < 0.3)
    coo = coo_dense.to_sparse()
    coo_rhs = torch.randn(8, 4, device=dev)

    def _native_coo():
        try:
            return ("ok", torch.sparse.mm(coo, coo_rhs))
        except Exception as e:  # noqa: BLE001
            return ("err", type(e).__name__, str(e)[:120])

    native_coo_before = _native_coo()

    reg.CALL_COUNT["_sparse_mm"] = 0
    _CALLS = {"n": 0}
    lib = reg.register_a1(profile.dispatch_key, counter=_CALLS)
    assert lib is not None

    m, k, n = 64, 32, 64   # 台账 N=64 对照尺寸
    dense = torch.rand(m, k, device=dev) * (
        torch.rand(m, k, device=dev) < 0.3)
    a = dense.to_sparse_csr()
    b = torch.randn(k, n, dtype=torch.float32, device=dev)

    # 1) 拦截验证: torch.sparse.mm（→ aten::_sparse_mm）命中
    before = reg.CALL_COUNT["_sparse_mm"]
    out = torch.sparse.mm(a, b)
    assert reg.CALL_COUNT["_sparse_mm"] > before, "aten::_sparse_mm 未被拦截"
    assert _CALLS["n"] > 0
    exp = spmm_reference(a.cpu(), b.cpu()).to(dev)
    err = (out.float() - exp.float()).abs().max().item()
    assert err < 1e-4, f"拦截后精度 err={err}"

    # 1b) 原语直调同样命中
    before2 = reg.CALL_COUNT["_sparse_mm"]
    torch.ops.aten._sparse_mm(a, b)
    assert reg.CALL_COUNT["_sparse_mm"] > before2, "_sparse_mm 直调未命中"

    # 1c) 非 CSR 回退（issue #74 复审第 1 点）: 注册前后原生结果/错误一致,
    #     不递归、不计数。
    before_coo_count = reg.CALL_COUNT["_sparse_mm"]
    native_coo_after = _native_coo()
    assert native_coo_before[0] == native_coo_after[0], (
        f"COO 回退改变了原生结果/错误: {native_coo_before} -> "
        f"{native_coo_after}")
    assert native_coo_after[0] != "err" or native_coo_after[1] != "RecursionError"
    if native_coo_before[0] == "ok":
        assert torch.allclose(native_coo_before[1], native_coo_after[1],
                              rtol=1e-5, atol=1e-5), "COO 回退数值不一致"
    assert reg.CALL_COUNT["_sparse_mm"] == before_coo_count, (
        "非 CSR 回退不应计入交付实现命中")

    # 2) 稠密 mm 别名不受扰（issue #57: 保留稠密 mm 现有行为）
    a2 = torch.randn(16, 32, dtype=torch.float32, device=dev)
    b2 = torch.randn(32, 8, dtype=torch.float32, device=dev)
    before3 = reg.CALL_COUNT["_sparse_mm"]
    dense_out = torch.mm(a2, b2)
    assert reg.CALL_COUNT["_sparse_mm"] == before3, "稠密 mm 被误拦截"
    ref = a2 @ b2
    assert (dense_out - ref).abs().max().item() < 1e-5, "稠密 mm 行为改变"

    # 3) 反向链路（自建 Function vs CPU 稀疏 autograd 参考）
    b3 = torch.randn(32, 16, dtype=torch.float32, device=dev,
                     requires_grad=True)
    out3 = torch.sparse.mm(a, b3)
    out3.sum().backward()
    assert b3.grad is not None and torch.isfinite(b3.grad).all()
    # CPU 参考梯度（dB = Aᵀ @ ones）。注意: CSR 的 .t() 返回 CSC（layout
    # 翻转, 平台/ATen 语义）——须 .to_sparse_csr() 转回再喂 reference。
    g = torch.ones_like(out3).cpu()
    aT = a.cpu().t().to_sparse_csr()
    rB = spmm_reference(aT, g)
    err = (b3.grad.cpu() - rB).abs().max().item()
    assert err < 1e-4, f"反向 dB err={err}"

    # 4) fp16/bf16 容差
    for dt in (torch.float16, torch.bfloat16):
        a16 = dense.to(dt).to_sparse_csr()
        b16 = b.to(dt)
        got = torch.sparse.mm(a16, b16)
        exp16 = spmm_reference(a16.cpu(), b16.cpu()).to(dev)
        e = (got.float() - exp16.float()).abs().max().item()
        assert e < 1e-2, f"{dt} err={e}"

    # 5) 平台边界（如实登记, 不算失败）: inference_mode 下 AutogradCUDA
    #    零命中（known-issues #19.3）。p800 无原生可回退 → 该调用直接抛
    #    cusparseCreate 初始化错误, 如实记录（thead-ppu 上原生可用不抛）。
    with torch.inference_mode():
        before_i = reg.CALL_COUNT["_sparse_mm"]
        try:
            torch.ops.aten._sparse_mm(a, b)
            error_i = None
        except Exception as e:  # noqa: BLE001
            error_i = f"{type(e).__name__}: {str(e)[:80]}"
        hits_i = reg.CALL_COUNT["_sparse_mm"] - before_i
    note = (f"inference_mode 命中 {hits_i}（known-issues #19.3 边界）"
            + (f"; inference_mode 调用异常: {error_i}" if error_i else ""))

    # 5b) 反向梯度标志透传（issue #74 复审第 2 点）: Ascend 后端按
    #     need_vals/need_dense 真实裁剪；只求 dB / 只求 d_vals / 两者。
    flags = None
    if profile.name == "ascend910":
        from kernel import platform as pf
        backend = pf.get_backend(profile.name)
        g = torch.randn(m, n, dtype=torch.float32, device=dev)
        dv, db = pf.spmm_backward(backend, a, b, g,
                                  need_vals=False, need_dense=True)
        assert dv is None and db is not None and db.shape == b.shape
        dv2, db2 = pf.spmm_backward(backend, a, b, g,
                                    need_vals=True, need_dense=False)
        assert dv2 is not None and db2 is None
        dv3, db3 = pf.spmm_backward(backend, a, b, g,
                                    need_vals=False, need_dense=False)
        assert dv3 is None and db3 is None
        flags = {"dB_only": True, "dvals_only": True, "neither": True}

    # 6) p800 边界（评审 2026-11-30 第 2 点）: 空 dense 末维、nnz=0
    #    （不分块时反向步长 0）、混 dtype 在 kernel 入口显式拒绝
    boundary = None
    if profile.name == "p800-kunlunxin":
        import os

        from kernel.p800_kunlunxin import spmm as p800_spmm
        from kernel.p800_kunlunxin import spmm_backward as p800_bwd

        # 6a) CSR(2,2) × dense(2,0) → (2,0)（此前除零; 反向 d_vals 恒 0）
        csr22 = torch.tensor([[1.0, 2.0], [3.0, 4.0]],
                             device=dev).to_sparse_csr()
        assert csr22.values().shape[0] == 4
        d0 = torch.randn(2, 0, device=dev)
        out0 = p800_spmm(csr22, d0)
        assert out0.shape == (2, 0), f"空末维输出形状 {tuple(out0.shape)}"
        dv, db = p800_bwd(csr22, d0, torch.randn(2, 0, device=dev))
        assert dv.shape == (4,) and (dv == 0).all() and db.shape == (2, 0)

        # 6b) nnz=0 + 不分块（SPMM_P800_CHUNK_ELEMS=0）: 反向 step=0 不再出错
        saved_chunk = os.environ.get("SPMM_P800_CHUNK_ELEMS")
        os.environ["SPMM_P800_CHUNK_ELEMS"] = "0"
        try:
            csr_empty = torch.zeros(2, 3, device=dev).to_sparse_csr()
            assert csr_empty.values().shape[0] == 0
            out_e = p800_spmm(csr_empty, torch.randn(3, 2, device=dev))
            assert out_e.shape == (2, 2) and (out_e == 0).all()
            dv_e, _ = p800_bwd(csr_empty, torch.randn(3, 2, device=dev),
                               torch.randn(2, 2, device=dev))
            assert dv_e.shape == (0,)
        finally:
            if saved_chunk is None:
                os.environ.pop("SPMM_P800_CHUNK_ELEMS", None)
            else:
                os.environ["SPMM_P800_CHUNK_ELEMS"] = saved_chunk

        # 6c) 混 dtype 在 kernel 入口显式拒绝（此前与注册层口径不一:
        #     误比较 csr.values() 与 csr 自身, 混 dtype 静默放行）
        raised = False
        try:
            p800_spmm(csr22, torch.randn(2, 2, device=dev).half())
        except ValueError as e:
            assert "same dtype" in str(e)
            raised = True
        assert raised, "混 dtype 未在 kernel 入口显式拒绝"
        boundary = "empty-dense/empty-nnz/mixed-dtype OK"

    return {"ok": True,
            "registered": f"aten::_sparse_mm@{profile.dispatch_key}",
            "intercepted_calls": reg.CALL_COUNT["_sparse_mm"],
            "dense_mm_untouched": True,
            "inference_mode_note": note,
            "boundary": boundary,
            "backward_flags": flags}


if __name__ == "__main__":
    from _profile import load_profile
    print(run(load_profile(sys.argv[1] if len(sys.argv) > 1 else "thead-ppu")))
