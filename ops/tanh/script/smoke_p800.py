#!/usr/bin/env python3
"""P800 最小烟测：17/255/257 × 三 dtype 的 forward/backward。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent.parent))

# wt-2026-12-13-fix
# wt <liyanze1560495@hotmail.com>


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    from ops.tanh.kernel.triton_level import (
        tanh_backward_flaggems, tanh_flaggems,
    )

    tolerances = {
        torch.float16: 1e-3,
        torch.bfloat16: 8e-3,
        torch.float32: 2e-6,
    }
    records = []
    for n_elements in (17, 255, 257):
        for dtype, atol in tolerances.items():
            dtype_name = str(dtype).replace("torch.", "")
            print(f"START numel={n_elements} dtype={dtype_name}", flush=True)
            x = torch.linspace(-8, 8, n_elements, dtype=torch.float32)
            x = x.to(device=args.device, dtype=dtype)
            print(f"INPUT numel={n_elements} dtype={dtype_name}", flush=True)
            expected = torch.tanh(x)
            torch.cuda.synchronize()
            print(f"NATIVE numel={n_elements} dtype={dtype_name}", flush=True)
            got = tanh_flaggems(x)
            torch.cuda.synchronize()
            print(f"CANDIDATE numel={n_elements} dtype={dtype_name}", flush=True)
            torch.testing.assert_close(got, expected, atol=atol, rtol=atol)
            grad = torch.linspace(-1, 1, n_elements, dtype=torch.float32)
            grad = grad.to(device=args.device, dtype=dtype)
            got_grad = tanh_backward_flaggems(grad, got)
            expected_grad = (
                grad.float() * (1.0 - got.float() * got.float())
            ).to(dtype)
            torch.testing.assert_close(
                got_grad, expected_grad, atol=atol, rtol=atol)
            torch.cuda.synchronize()
            print(f"BACKWARD numel={n_elements} dtype={dtype_name}", flush=True)
            records.append({
                "numel": n_elements,
                "dtype": dtype_name,
                "max_abs": float((got.float() - expected.float()).abs().max()),
                "backward_max_abs": float(
                    (got_grad.float() - expected_grad.float()).abs().max()),
            })
            print(f"PASS numel={n_elements} dtype={dtype_name}", flush=True)
    torch.cuda.synchronize()
    print(json.dumps({
        "ok": True, "device": args.device, "cases": len(records),
        "records": records,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
