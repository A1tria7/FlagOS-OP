#!/usr/bin/env python3
"""性能测试（_to_copy 单算子）: 8192×8192 fp16 -> fp32 类型转换，短采样 + 同步。

用法:
  python3 script/bench_perf.py --device npu:0 --src-dtype float16 --dst-dtype float32 --shape 8192 8192
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.perf import bench  # noqa: E402


def _load(rel: str, entry: str):
    spec = importlib.util.spec_from_file_location(rel.replace("/", "_")[:-3], HERE / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, entry)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--shape", type=int, nargs=2, default=[8192, 8192])
    ap.add_argument("--src-dtype", default="float16")
    ap.add_argument("--dst-dtype", default="float32")
    ap.add_argument("--impl", default="triton", help="reference | torch | triton")
    args = ap.parse_args()
    if str(args.device).startswith("npu"):
        import torch_npu  # noqa: F401

    IMPLS = {
        "reference": ("reference.py", "_to_copy_reference"),
        "torch": ("kernel/torch_level.py", "_to_copy_torch"),
        "triton": ("kernel/triton_level.py", "_to_copy_triton"),
    }
    fn = _load(*IMPLS[args.impl])
    sdt = getattr(torch, args.src_dtype)
    ddt = getattr(torch, args.dst_dtype)
    x = torch.randn(*args.shape, dtype=sdt, device=args.device)
    t = bench(lambda: fn(x, dtype=ddt), warmup=20, iters=100, device=args.device)
    bytes_ = x.numel() * (x.element_size() + torch.tensor([], dtype=ddt).element_size())
    print(
        f"{args.impl} @ {tuple(args.shape)} {args.src_dtype}->{args.dst_dtype}: "
        f"{t:.3f}ms ({bytes_ / t / 1e6:.0f} GB/s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
