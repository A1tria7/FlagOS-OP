# kernel 层直测: 四重载契约（dtype / device / other / dtype_layout）/ 零拷贝别名 vs copy=True 新存储 / 哨兵 / 性能。
#
# Daizijian258 2026-12-25-fix 新增 Ascend 910C aten::to kernel 层验证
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

    from kernel.torch_level import to_torch
    from kernel.triton_level import to_triton
    from reference import to_reference

    dev = profile.torch_device
    if str(dev).startswith("npu"):
        import torch_npu  # noqa: F401
    dts = (torch.bfloat16, torch.float16, torch.float32)
    tol = {torch.float32: 1e-5, torch.float16: 1e-2, torch.bfloat16: 1e-2}
    max_err = 0.0

    # 1) 零拷贝别名快路径 (copy=False) vs 强制新存储 (copy=True) vs memory_format=contiguous_format
    for dt in dts:
        x = torch.randn(64, 128, dtype=dt, device=dev)
        assert to_triton(x, dtype=dt, copy=False) is x, f"{dt} copy=False 未返回别名"
        x_copy = to_triton(x, dtype=dt, copy=True)
        assert x_copy is not x and x_copy.data_ptr() != x.data_ptr() and torch.equal(x_copy, x)
        xt = x.t()
        assert to_triton(xt, dtype=dt, copy=False) is xt, "转置视图 preserve_format copy=False 应返回别名"
        xt_c = to_triton(xt, dtype=dt, copy=False, memory_format=torch.contiguous_format)
        assert xt_c is not xt and xt_c.is_contiguous() and torch.equal(xt_c, xt.contiguous())

    # 2) 多 shape × 异 dtype 转换 + to(other=...) 契约
    for shape in [(64, 1024), (1, 14336), (8, 5000), (128, 5120), (7, 4097)]:
        for sdt in dts:
            for tdt in dts:
                if sdt == tdt:
                    continue
                x = torch.randn(*shape, dtype=sdt, device=dev) * 2
                got = to_triton(x, dtype=tdt)
                exp = to_reference(x, dtype=tdt)
                assert got.dtype == tdt and got.stride() == exp.stride()
                err = (got.float() - exp.float()).abs().max().item()
                assert err < tol[tdt], f"{shape} {sdt}->{tdt} err={err}"
                max_err = max(max_err, err)

    other_t = torch.empty(4, dtype=torch.bfloat16, device=dev)
    x_other = torch.randn(129, 257, dtype=torch.float32, device=dev).t()
    got_other = to_triton(x_other, other=other_t)
    exp_other = to_reference(x_other, other=other_t)
    assert got_other.dtype == torch.bfloat16 and got_other.stride() == exp_other.stride()
    assert torch.equal(got_other, exp_other)
    got_other_p = to_triton(x_other, other=other_t, memory_format=torch.preserve_format)
    exp_other_p = to_reference(x_other, other=other_t, memory_format=torch.preserve_format)
    assert got_other_p.stride() == x_other.stride() == exp_other_p.stride()
    assert torch.equal(got_other_p, exp_other_p)

    # 3) 跨设备 H2D / D2H（含 pin_memory=True）与全整型/布尔转换
    cpu_t = torch.randint(-90, 90, (37, 259), dtype=torch.int32)
    npu_bf16 = to_triton(cpu_t, dtype=torch.bfloat16, device=dev)
    assert npu_bf16.device.type == "npu" and npu_bf16.dtype == torch.bfloat16
    back_i32 = to_triton(npu_bf16, dtype=torch.int32, device="cpu", pin_memory=True)
    assert back_i32.device.type == "cpu" and back_i32.is_pinned() and torch.equal(back_i32, cpu_t)

    # 4) 哨兵: 确定性 + 输入敏感
    sx = torch.randn(64, 1024, dtype=torch.float16, device=dev)
    so1 = to_triton(sx, dtype=torch.float32)
    assert torch.equal(so1, to_triton(sx, dtype=torch.float32)), "同输入两次调用不一致"
    assert not torch.equal(so1, to_triton(sx + 1, dtype=torch.float32)), "输出不随输入变化"

    # 5) 三方一致
    cx = torch.randn(1024, 1024, dtype=torch.bfloat16, device=dev)
    assert torch.equal(to_triton(cx, dtype=torch.float32), to_torch(cx, dtype=torch.float32))

    # 6) 性能: 8192² fp16 -> fp32
    bx = torch.randn(8192, 8192, dtype=torch.float16, device=dev)
    t_ms = _bench(lambda: to_triton(bx, dtype=torch.float32), dev)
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
        from kernel.triton_level import to_triton

        return lambda: to_triton(x, dtype=torch.float32)

    def bw(t):
        return {"GBps": 8192 * 8192 * (2 + 4) / t / 1e6}

    return [PerfCase("ops.to.triton", group="ops", level="kernel", make_fn=make, derived=bw)]


if __name__ == "__main__":
    from common.device import load_profile

    print(run(load_profile(sys.argv[1] if len(sys.argv) > 1 else "ascend910")))
