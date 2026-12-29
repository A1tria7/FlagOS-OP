"""kernel 层：尺寸、dtype、布局、特殊值、反向与哨兵。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OP_DIR))
sys.path.insert(0, str(OP_DIR.parent.parent))

# wt-2026-12-13-fix
# wt <liyanze1560495@hotmail.com>


def _sync(device: str) -> None:
    import torch
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def _bench(fn, device: str, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    return (time.perf_counter() - start) * 1000.0 / iters


def _finite_max_abs(got, expected) -> float:
    import torch
    finite = torch.isfinite(expected.float())
    if not bool(finite.any()):
        return 0.0
    return (got.float()[finite] - expected.float()[finite]).abs().max().item()


def run(profile):
    import torch
    from ops.tanh.kernel.triton_level import (
        tanh_backward_flaggems, tanh_flaggems,
    )
    from ops.tanh.reference import tanh_reference

    device = profile.torch_device
    tolerances = {
        torch.float16: (1e-3, 1e-3),
        torch.bfloat16: (8e-3, 8e-3),
        torch.float32: (2e-6, 2e-5),
    }
    shapes = [
        (), (1,), (17,), (255,), (256,), (257,),
        (511,), (512,), (513,),
        (65535,), (65536,), (65537,),
        (64, 1024), (1, 14336), (8, 5000), (7, 4097),
        (2, 128, 768), (2, 64, 4096), (1, 4, 32, 512),
    ]
    max_abs = 0.0
    forward_cases = 0
    backward_cases = 0

    for shape in shapes:
        for dtype, (atol, rtol) in tolerances.items():
            x = torch.randn(shape, dtype=dtype, device=device) * 6
            got, expected = tanh_flaggems(x), tanh_reference(x)
            torch.testing.assert_close(got, expected, atol=atol, rtol=rtol)
            assert got.shape == x.shape and got.dtype == x.dtype
            max_abs = max(max_abs, _finite_max_abs(got, expected))
            forward_cases += 1

    for dtype, (atol, rtol) in tolerances.items():
        layouts = [
            torch.randn(129, 67, dtype=dtype, device=device).t(),
            torch.randn(128, 130, dtype=dtype, device=device)[::2, 1::3],
            torch.randn(1, 257, dtype=dtype, device=device).expand(8, 257),
        ]
        for x in layouts:
            assert not x.is_contiguous()
            got, expected = tanh_flaggems(x), tanh_reference(x)
            torch.testing.assert_close(got, expected, atol=atol, rtol=rtol)
            max_abs = max(max_abs, _finite_max_abs(got, expected))
            forward_cases += 1

    ieee_values = [-float("inf"), -100.0, -20.0, -1.0, -0.0,
                   0.0, 1.0, 20.0, 100.0, float("inf"), float("nan")]
    for dtype, (atol, rtol) in tolerances.items():
        empty = torch.empty((0, 7), device=device, dtype=dtype)
        assert tanh_flaggems(empty).shape == empty.shape
        forward_cases += 1
        special = torch.tensor(ieee_values, device=device, dtype=dtype)
        got, expected = tanh_flaggems(special), tanh_reference(special)
        torch.testing.assert_close(
            got, expected, atol=atol, rtol=rtol, equal_nan=True)
        assert torch.equal(torch.isnan(got), torch.isnan(expected))
        max_abs = max(max_abs, _finite_max_abs(got, expected))
        forward_cases += 1

    for dtype in (torch.int32, torch.int64, torch.bool):
        x = (torch.tensor([False, True], device=device) if dtype == torch.bool
             else torch.arange(-32, 32, dtype=dtype, device=device))
        got, expected = tanh_flaggems(x), tanh_reference(x)
        assert got.dtype == expected.dtype == torch.float32
        torch.testing.assert_close(got, expected)
        forward_cases += 1

    for shape in ((17,), (255,), (2, 64, 4096)):
        for dtype, (atol, rtol) in tolerances.items():
            x = torch.randn(shape, dtype=dtype, device=device) * 3
            y = tanh_flaggems(x)
            grad = torch.randn_like(y)
            got = tanh_backward_flaggems(grad, y)
            expected = (grad.float() * (1.0 - y.float() * y.float())).to(dtype)
            torch.testing.assert_close(got, expected, atol=atol, rtol=rtol)
            backward_cases += 1

    sentinel = torch.randn(4097, dtype=torch.float32, device=device)
    first = tanh_flaggems(sentinel)
    assert torch.equal(first, tanh_flaggems(sentinel))
    assert not torch.equal(first, tanh_flaggems(sentinel + 0.5))

    perf_x = torch.randn(2048, 2048, dtype=torch.float32, device=device)
    candidate_ms = _bench(lambda: tanh_flaggems(perf_x), device)
    native_ms = _bench(lambda: torch.tanh(perf_x), device)
    return {
        "ok": True,
        "forward_cases": forward_cases,
        "backward_cases": backward_cases,
        "shape_count": len(shapes),
        "max_abs": max_abs,
        "sentinel": "deterministic+sensitive",
        "candidate_ms": round(candidate_ms, 6),
        "native_ms": round(native_ms, 6),
        "speedup_vs_native": round(native_ms / candidate_ms, 4),
    }


def perf_cases(profile):
    from common.perf import PerfCase
    from ops.tanh.kernel.triton_level import tanh_flaggems

    def make(p):
        import torch
        x = torch.randn(2048, 2048, dtype=torch.float32,
                        device=p.torch_device)
        return lambda: tanh_flaggems(x)

    def bandwidth(latency_ms):
        return {"GBps": 2048 * 2048 * 4 * 2 / latency_ms / 1e6}

    return [PerfCase("ops.tanh.flaggems", group="ops", level="kernel",
                     make_fn=make, derived=bandwidth)]


if __name__ == "__main__":
    from ops.tanh._profile import load_profile
    print(run(load_profile(sys.argv[1] if len(sys.argv) > 1
                           else "p800-kunlunxin-gems5")))
