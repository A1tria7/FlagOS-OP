# kernel 层直测: 精度 / 新存储分配 / stride 保留契约 / 跨设备 H2D&D2H / 哨兵 / 性能。
#
# Daizijian258 2026-12-25-fix 新增 Ascend 910C aten::_to_copy kernel 层验证
# # Daizijian258 <Fighter141@users.noreply.github.com>
from __future__ import annotations

import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OP_DIR))
sys.path.insert(0, str(OP_DIR.parent.parent))


def _sync(dev):
    import torch

    if isinstance(dev, str) and dev.startswith("npu"):
        import torch_npu  # noqa: F401

        torch.npu.synchronize()
    elif isinstance(dev, str) and dev.startswith("mlu"):
        import torch_mlu  # noqa: F401

        torch.mlu.synchronize()
    elif isinstance(dev, str) and dev.startswith("cuda"):
        torch.cuda.synchronize(torch.device(dev))


def _bench(fn, dev, warmup=20, iters=100):
    import time

    for _ in range(warmup):
        fn()
    _sync(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(dev)
    return (time.perf_counter() - t0) / iters * 1000


def run(profile):
    import torch

    from kernel.torch_level import _to_copy_torch
    from kernel.triton_level import _to_copy_out_triton, _to_copy_triton
    from reference import _to_copy_reference

    dev = profile.torch_device
    if str(dev).startswith("npu"):
        import torch_npu  # noqa: F401
    dts = (torch.bfloat16, torch.float16, torch.float32)
    tol = {torch.float32: 1e-5, torch.float16: 1e-2, torch.bfloat16: 1e-2}
    max_err = 0.0

    # 1) 多 shape（含非整倍数 14336/5000/5120/4097）× 全浮点对（含同 dtype 新分配存储契约）
    for shape in [(64, 1024), (1, 14336), (8, 5000), (128, 5120), (7, 4097)]:
        for sdt in dts:
            for tdt in dts:
                x = torch.randn(*shape, dtype=sdt, device=dev) * 2
                got = _to_copy_triton(x, dtype=tdt)
                exp = _to_copy_reference(x, dtype=tdt)
                assert got is not x and got.data_ptr() != x.data_ptr(), "_to_copy 必须分配新存储"
                assert got.dtype == tdt and got.stride() == exp.stride()
                err = (got.float() - exp.float()).abs().max().item()
                assert err < tol[tdt], f"{shape} {sdt}->{tdt} err={err}"
                max_err = max(max_err, err)

    # 2) 非连续视图: preserve_format 保留稠密转置/permute 步长 vs contiguous_format 融合转置转换
    t_in = torch.randn(256, 128, dtype=torch.float16, device=dev).t()
    t_pres = _to_copy_triton(t_in, dtype=torch.float32, memory_format=torch.preserve_format)
    t_ref_pres = _to_copy_reference(t_in, dtype=torch.float32, memory_format=torch.preserve_format)
    assert t_pres.stride() == t_in.stride() == t_ref_pres.stride(), f"preserve_format stride {t_pres.stride()}"
    assert torch.equal(t_pres, t_ref_pres)

    t_contig = _to_copy_triton(t_in, dtype=torch.float32, memory_format=torch.contiguous_format)
    t_ref_contig = _to_copy_reference(t_in, dtype=torch.float32, memory_format=torch.contiguous_format)
    assert t_contig.is_contiguous() and torch.equal(t_contig, t_ref_contig)

    p_in = torch.randn(4, 16, 16, 32, dtype=torch.bfloat16, device=dev).permute(0, 2, 3, 1)
    p_pres = _to_copy_triton(p_in, dtype=torch.float32, memory_format=torch.preserve_format)
    p_ref = _to_copy_reference(p_in, dtype=torch.float32, memory_format=torch.preserve_format)
    assert p_pres.stride() == p_in.stride() == p_ref.stride() and torch.equal(p_pres, p_ref)

    p_none = _to_copy_triton(p_in, dtype=torch.float32)
    p_ref_none = _to_copy_reference(p_in, dtype=torch.float32)
    assert p_none.stride() == p_ref_none.stride() and torch.equal(p_none, p_ref_none)

    p_contig = _to_copy_triton(p_in, dtype=torch.float16, memory_format=torch.contiguous_format)
    p_ref_c = _to_copy_reference(p_in, dtype=torch.float16, memory_format=torch.contiguous_format)
    assert p_contig.is_contiguous() and torch.equal(p_contig, p_ref_c)

    # 非稠密步长切片 + expand 广播视图
    sl_in = torch.randn(512, 512, dtype=torch.float32, device=dev)[::2, 1::3]
    sl_out = _to_copy_triton(sl_in, dtype=torch.float16)
    sl_ref = _to_copy_reference(sl_in, dtype=torch.float16)
    assert sl_out.is_contiguous() and torch.equal(sl_out, sl_ref)

    ex_in = torch.randn(1, 256, dtype=torch.float16, device=dev).expand(64, 256)
    ex_out = _to_copy_triton(ex_in, dtype=torch.bfloat16)
    ex_ref = _to_copy_reference(ex_in, dtype=torch.bfloat16)
    assert ex_out.is_contiguous() and torch.equal(ex_out, ex_ref)

    # 3) 全整型/布尔转换（含 bf16 <-> int32/bool 两阶段桥接与 fp32 -> uint8 截断）
    all_ext = (
        (torch.uint8, torch.float32),
        (torch.float32, torch.uint8),
        (torch.bfloat16, torch.int32),
        (torch.int32, torch.bfloat16),
        (torch.float16, torch.bool),
        (torch.bool, torch.bfloat16),
        (torch.int64, torch.float32),
        (torch.int16, torch.int64),
    )
    for sdt, tdt in all_ext:
        if sdt == torch.bool:
            c_in = torch.randint(0, 2, (37, 259), dtype=torch.int32).to(torch.bool)
        elif sdt == torch.uint8:
            c_in = torch.randint(0, 256, (37, 259), dtype=torch.int64).to(torch.uint8)
        elif not sdt.is_floating_point:
            c_in = torch.randint(-90, 90, (37, 259), dtype=torch.int64).to(sdt)
        else:
            c_in = (torch.randn(37, 259) * 5.0).to(sdt)
        exp_c = _to_copy_reference(c_in, dtype=tdt)
        got_n = _to_copy_triton(c_in.to(dev), dtype=tdt)
        assert got_n.dtype == tdt and torch.equal(got_n.cpu(), exp_c), f"ext {sdt}->{tdt} mismatch"

    # 4) PyACL 跨设备 H2D / D2H（含 preserve_format /默认 contiguous_format 与 pin_memory=True）及 _to_copy.out 重载
    h_src = torch.randn(129, 257, dtype=torch.float16).t()
    d_h2d_def = _to_copy_triton(h_src, dtype=torch.float32, device=dev)
    assert d_h2d_def.device.type == "npu" and d_h2d_def.is_contiguous()
    d_h2d = _to_copy_triton(h_src, dtype=torch.float32, device=dev, memory_format=torch.preserve_format)
    assert d_h2d.device.type == "npu" and d_h2d.stride() == h_src.stride()
    assert torch.equal(d_h2d.cpu(), _to_copy_reference(h_src, dtype=torch.float32, memory_format=torch.preserve_format))
    h_d2h = _to_copy_triton(d_h2d, dtype=torch.float16, device="cpu", pin_memory=True)
    assert h_d2h.device.type == "cpu" and h_d2h.is_pinned() and torch.equal(h_d2h, h_src)

    out_buf = torch.empty(64, 128, dtype=torch.float32, device=dev)
    in_buf = torch.randn(64, 128, dtype=torch.float16, device=dev)
    ret_out = _to_copy_out_triton(in_buf, out=out_buf)
    assert ret_out is out_buf and torch.equal(out_buf, _to_copy_reference(in_buf, dtype=torch.float32))

    # 5) 哨兵: 确定性 + 输入敏感
    sx = torch.randn(64, 1024, dtype=torch.float16, device=dev)
    so1 = _to_copy_triton(sx, dtype=torch.float32)
    assert torch.equal(so1, _to_copy_triton(sx, dtype=torch.float32)), "同输入两次调用不一致"
    assert not torch.equal(so1, _to_copy_triton(sx + 1, dtype=torch.float32)), "输出不随输入变化"

    # 6) 三方一致
    cx = torch.randn(1024, 1024, dtype=torch.bfloat16, device=dev)
    assert torch.equal(_to_copy_triton(cx, dtype=torch.float32), _to_copy_torch(cx, dtype=torch.float32))

    # 7) 性能: 8192² fp16 -> fp32
    bx = torch.randn(8192, 8192, dtype=torch.float16, device=dev)
    t_ms = _bench(lambda: _to_copy_triton(bx, dtype=torch.float32), dev)
    bytes_ = bx.numel() * (2 + 4)
    return {
        "ok": True,
        "max_err": round(max_err, 10),
        "sentinel": "deterministic+sensitive",
        "latency_ms": round(t_ms, 4),
        "GBps": round(bytes_ / t_ms / 1e6, 2),
    }


def perf_cases(profile):
    from common.perf import PerfCase

    def make(p):
        import torch

        if str(p.torch_device).startswith("npu"):
            import torch_npu  # noqa: F401
        x = torch.randn(8192, 8192, dtype=torch.float16, device=p.torch_device)
        from kernel.triton_level import _to_copy_triton

        return lambda: _to_copy_triton(x, dtype=torch.float32)

    def bw(t):
        return {"GBps": 8192 * 8192 * (2 + 4) / t / 1e6}

    return [PerfCase("ops._to_copy.triton", group="ops", level="kernel", make_fn=make, derived=bw)]


if __name__ == "__main__":
    from common.device import load_profile

    print(run(load_profile(sys.argv[1] if len(sys.argv) > 1 else "ascend910")))
