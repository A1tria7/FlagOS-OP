# 非 CSR 回退回归（issue #74 复审第 1 点）：
# CPU 等价基键注册后，COO × dense 必须走原生组合结果，不递归、不计数。
import torch


def test_noncsr_fallback_does_not_recurse_or_count():
    import ops.spmm.register as reg
    reg.CALL_COUNT["_sparse_mm"] = 0
    a = torch.randn(8, 8)
    mask = (torch.randn(8, 8) < 0.4).float()
    coo = (a * mask).to_sparse()
    b = torch.randn(8, 4)
    ref = torch.sparse.mm(coo, b)

    lib = torch.library.Library("aten", "IMPL")
    lib.impl("_sparse_mm", reg._sparse_mm_aten, "CPU")
    try:
        out = torch.sparse.mm(coo, b)
        assert torch.allclose(out, ref, rtol=1e-6, atol=1e-6)
        assert reg.CALL_COUNT["_sparse_mm"] == 0
        # 直接调用注册函数同样走回退且不计数
        out2 = reg._sparse_mm_aten(coo, b)
        assert torch.allclose(out2, ref, rtol=1e-6, atol=1e-6)
        assert reg.CALL_COUNT["_sparse_mm"] == 0
    finally:
        destroy = getattr(lib, "_destroy", None)
        if destroy is not None:
            destroy()
