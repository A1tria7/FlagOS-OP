#!/usr/bin/env python3
"""P800 tanh 前/反向 shape×dtype 性能矩阵（短采样、native 对照）。"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

# wt-2026-12-19-fix
# wt <liyanze1560495@hotmail.com>

SHAPES = [(17,), (255,), (257,), (4097,), (64, 1024),
          (2, 64, 4096), (2048, 2048)]
DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(torch.device(device))


def _bench(fn, device: str, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    _sync(device)
    return (time.perf_counter() - start) * 1000.0 / iterations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="p800-kunlunxin-gems5")
    parser.add_argument("--device", default=None)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    if args.device:
        os.environ["TANH_TEST_DEVICE"] = args.device

    from ops.tanh._profile import load_profile
    from ops.tanh.kernel.triton_level import (
        tanh_backward_flaggems, tanh_flaggems,
    )
    profile = load_profile(args.profile)
    device = profile.torch_device
    records = []
    generator = torch.Generator().manual_seed(20261219)
    for shape in SHAPES:
        for dtype in DTYPES:
            dtype_name = str(dtype).replace("torch.", "")
            x = (torch.randn(shape, generator=generator) * 3).to(
                device=device, dtype=dtype)
            grad = torch.randn(shape, generator=generator).to(
                device=device, dtype=dtype)
            candidate_output = tanh_flaggems(x)
            native_output = torch.tanh(x)

            candidate_fwd = _bench(lambda: tanh_flaggems(x), device,
                                   args.warmup, args.iterations)
            native_fwd = _bench(lambda: torch.tanh(x), device,
                                args.warmup, args.iterations)
            candidate_bwd = _bench(
                lambda: tanh_backward_flaggems(grad, candidate_output),
                device, args.warmup, args.iterations)
            native_bwd = _bench(
                lambda: torch.ops.aten.tanh_backward.default(
                    grad, native_output),
                device, args.warmup, args.iterations)
            records.append({
                "shape": list(shape), "numel": x.numel(),
                "dtype": dtype_name,
                "forward": {
                    "candidate_ms": candidate_fwd,
                    "native_ms": native_fwd,
                    "speedup": native_fwd / candidate_fwd,
                },
                "backward": {
                    "candidate_ms": candidate_bwd,
                    "native_ms": native_bwd,
                    "speedup": native_bwd / candidate_bwd,
                },
            })
            print(json.dumps(records[-1], ensure_ascii=False), flush=True)

    fwd_speedups = [r["forward"]["speedup"] for r in records]
    bwd_speedups = [r["backward"]["speedup"] for r in records]
    result = {
        "ok": True, "profile": profile.name, "device": device,
        "warmup": args.warmup, "iterations": args.iterations,
        "case_count": len(records),
        "forward_geomean_speedup": math.exp(
            sum(math.log(v) for v in fwd_speedups) / len(fwd_speedups)),
        "backward_geomean_speedup": math.exp(
            sum(math.log(v) for v in bwd_speedups) / len(bwd_speedups)),
        "forward_wins": sum(v > 1.0 for v in fwd_speedups),
        "backward_wins": sum(v > 1.0 for v in bwd_speedups),
        "records": records,
    }
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(
            result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "records"},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
