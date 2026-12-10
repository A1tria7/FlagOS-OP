# kernel 层直测: 精度 / 哨兵 / 性能（issue #55 交付要求 3）。
#
# 覆盖: 2D/3D/广播批维/向量形态 × 3 dtype; GEMM 5e-2 rel 判卷;
# 非整倍数 K/M/N（5000/5120/4097）; 哨兵: 确定性 + 输入敏感。
from __future__ import annotations

import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
ROOT = OP_DIR.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops.matmul.reference import matmul_reference  # noqa: E402


def _relerr(got, exp):
    denom = exp.float().abs().clamp_min(1.0)
    return ((got.float() - exp.float()).abs() / denom).max().item()


def _sync(dev):
    import torch
    if isinstance(dev, str) and dev.startswith("cuda"):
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


def _run_p800(dev):
    import torch
    import yaml
    from ops.matmul.kernel.backends.p800_kunlunxin import matmul_p800, matmul_backward_p800
    from ops.matmul.reference import matmul_backward_reference
    from ops.matmul.script.check_accuracy import error, to_device
    from ops.matmul.script.gen_golden import make_case

    spec = yaml.safe_load((OP_DIR / "goldendata/inputs_spec.yaml").read_text())
    tolerance = spec["tolerance"]
    worst = 0.0
    checked = 0
    for i, case in enumerate(spec["cases"]):
        for name in spec["dtypes"]:
            a, b, g = make_case(case, getattr(torch, name), spec["seed_base"] + i)
            expected = (matmul_reference(a, b), *matmul_backward_reference(a, b, g))
            a, b, g = (to_device(t, dev) for t in (a, b, g))
            if case["name"] == "zero_stride":
                assert a.stride(-2) == g.stride(-2) == 0
            actual = (matmul_p800(a, b), *matmul_backward_p800(a, b, g))
            for got, exp in zip(actual, expected):
                err, zero = error(got, exp)
                assert err <= (tolerance["zero_abs"][name] if zero else tolerance["gemm_rel"]), (
                    case["name"], name, err)
                worst = max(worst, err)
            checked += 1

    a = torch.ones(63, 127, device=dev, dtype=torch.bfloat16)
    b = torch.ones(127, 65, device=dev, dtype=torch.bfloat16)
    out = matmul_p800(a, b)
    assert torch.equal(out, matmul_p800(a, b)), "repeated input changed output"
    assert not torch.equal(out, matmul_p800(a * 2, b)), "output insensitive to input"
    triton_ms = _bench(lambda: matmul_p800(a, b), dev)
    native_ms = _bench(lambda: torch.matmul(a, b), dev)
    return {"ok": True, "checked": checked, "max_error": worst,
            "sentinel": "deterministic+sensitive", "latency_ms": triton_ms,
            "native_latency_ms": native_ms}


def _run_backend(profile):
    import torch
    import yaml

    from ops.matmul.reference import matmul_backward_reference, matmul_reference
    from ops.matmul.register import direct_implementation
    from ops.matmul.script.check_accuracy import error, to_device
    from ops.matmul.script.gen_golden import make_case

    forward, backward, _ = direct_implementation(profile)
    spec = yaml.safe_load((OP_DIR / "goldendata/inputs_spec.yaml").read_text())
    tolerance = spec["tolerance"]
    supported = ({"float32", "bfloat16"} if profile.vendor == "biren"
                 else set(spec["dtypes"]))
    worst = 0.0
    checked = 0
    for index, case in enumerate(spec["cases"]):
        for dtype_name in spec["dtypes"]:
            if dtype_name not in supported:
                continue
            a, b, grad = make_case(
                case, getattr(torch, dtype_name), spec["seed_base"] + index
            )
            expected = (
                matmul_reference(a, b),
                *matmul_backward_reference(a, b, grad),
            )
            a, b, grad = (
                to_device(tensor, profile.torch_device)
                for tensor in (a, b, grad)
            )
            actual = (forward(a, b), *backward(a, b, grad))
            for got, reference in zip(actual, expected):
                value, zero = error(got, reference)
                limit = (tolerance["zero_abs"][dtype_name] if zero
                         else tolerance["gemm_rel"])
                assert value <= limit, (
                    profile.name, case["name"], dtype_name, value, limit
                )
                worst = max(worst, value)
            checked += 1

    a = torch.ones(63, 127, device=profile.torch_device,
                   dtype=torch.bfloat16)
    b = torch.ones(127, 65, device=profile.torch_device,
                   dtype=torch.bfloat16)
    out = forward(a, b)
    assert torch.equal(out, forward(a, b)), "repeated input changed output"
    assert not torch.equal(out, forward(a * 2, b)), \
        "output insensitive to input"
    return {"ok": True, "checked": checked, "max_error": worst,
            "sentinel": "deterministic+sensitive"}


def run(profile):
    if profile.vendor == "kunlunxin":
        return _run_p800(profile.torch_device)
    if profile.vendor in ("cambricon", "biren", "ascend"):
        return _run_backend(profile)
    if profile.vendor != "thead":
        raise ValueError(f"matmul kernel has no backend for {profile.name}")
    import torch

    from ops.matmul.kernel.thead_ppu import matmul_ppu

    dev = profile.torch_device
    dts = (torch.float32, torch.float16, torch.bfloat16)
    worst = 0.0

    # 1) 精度: 多形态 × 3 dtype（GEMM 5e-2 rel 判卷）
    cases = [  # (self_shape, other_shape)
        ((64, 128), (128, 96)),          # 2D 基础
        ((64, 5000), (5000, 512)),       # 非整倍数 K
        ((5120, 128), (128, 4097)),      # 非整倍数 M/N
        ((1, 128), (128, 96)),           # 向量-矩阵（1×K）
        ((64, 128), (128, 1)),           # 矩阵-向量
        ((4, 64, 128), (128, 96)),       # 3D @ 2D 广播
        ((4, 64, 128), (4, 128, 96)),    # 3D @ 3D
        ((4, 1, 64, 128), (2, 128, 96)),  # 批维广播
    ]
    for sshape, oshape in cases:
        for dt in dts:
            a = (torch.randn(*sshape, dtype=torch.float32,
                             device=dev) * 0.5).to(dt)
            b = (torch.randn(*oshape, dtype=torch.float32,
                             device=dev) * 0.5).to(dt)
            got = matmul_ppu(a, b)
            exp = matmul_reference(a, b).to(dev)
            assert got.shape == exp.shape, f"{sshape}@{oshape} shape"
            err = _relerr(got, exp)
            assert err < 5e-2, f"matmul {sshape}@{oshape} {dt} rel={err}"
            worst = max(worst, err)

    # 2) 哨兵: 确定性 + 输入敏感
    a = torch.randn(64, 128, dtype=torch.float16, device=dev)
    b = torch.randn(128, 96, dtype=torch.float16, device=dev)
    o1 = matmul_ppu(a, b)
    assert torch.equal(o1, matmul_ppu(a, b)), "同输入两次调用不一致"
    assert not torch.equal(o1, matmul_ppu(a + 1, b)), \
        "输出不随输入变化（疑似静默 no-op）"

    # 3) 梯度链路: 原生 autograd 节点（mm backward）
    ag = torch.randn(32, 64, dtype=torch.float32, device=dev,
                     requires_grad=True)
    bg = torch.randn(64, 32, dtype=torch.float32, device=dev,
                     requires_grad=True)
    matmul_ppu(ag, bg).sum().backward()
    assert ag.grad is not None and bg.grad is not None
    assert torch.isfinite(ag.grad).all()

    # 4) 性能: 短采样, Transformer 典型 GEMM（M=N=K=4096）
    a = torch.randn(4096, 4096, dtype=torch.float16, device=dev)
    b = torch.randn(4096, 4096, dtype=torch.float16, device=dev)
    t_ms = _bench(lambda: matmul_ppu(a, b), dev)
    flops = 2 * 4096 ** 3
    native_t = _bench(lambda: torch.matmul(a, b), dev)

    return {"ok": True, "max_rel_err": round(worst, 6),
            "sentinel": "deterministic+sensitive",
            "latency_ms": round(t_ms, 4),
            "native_latency_ms": round(native_t, 4),
            "TFLOPS": round(flops / t_ms / 1e9, 2)}


def perf_cases(profile):
    from ops.matmul.example import perf_cases as platform_perf_cases
    return platform_perf_cases(profile)


if __name__ == "__main__":
    from ops.matmul._profile import load_profile
    print(run(load_profile(sys.argv[1] if len(sys.argv) > 1 else "thead-ppu")))
