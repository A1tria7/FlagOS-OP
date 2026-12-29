#!/usr/bin/env python3
"""读取 CPU 黄金数据，校验 P800 tanh 前向与反向。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

# wt-2026-12-19-fix
# wt <liyanze1560495@hotmail.com>

TOLERANCE = {
    "float16": (1e-3, 1e-3),
    "bfloat16": (8e-3, 8e-3),
    "float32": (2e-6, 2e-5),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", choices=("flaggems", "native"),
                        default="flaggems")
    parser.add_argument("--profile", default="p800-kunlunxin-gems5")
    parser.add_argument("--device", default=None)
    parser.add_argument("--per-item", default=None)
    args = parser.parse_args()
    if args.device:
        os.environ["TANH_TEST_DEVICE"] = args.device

    from ops.tanh._profile import load_profile
    from ops.tanh.kernel.triton_level import (
        tanh_backward_flaggems, tanh_flaggems,
    )
    profile = load_profile(args.profile)
    device = profile.torch_device
    data_dir = HERE / "goldendata/data"
    index = json.loads((data_dir / "index.json").read_text(encoding="utf-8"))
    passed = 0
    worst = 0.0
    records = []
    for item in index["files"]:
        path = data_dir / item["file"]
        if _sha256(path) != item["sha256"]:
            raise RuntimeError(f"golden sha256 mismatch: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        x = payload["x"].to(device)
        expected = payload["expected"].to(device)
        if item["tag"] == "backward":
            grad = payload["grad"].to(device)
            if args.impl == "flaggems":
                output = tanh_flaggems(x)
                got = tanh_backward_flaggems(grad, output)
            else:
                output = torch.tanh(x)
                got = torch.ops.aten.tanh_backward.default(grad, output)
        else:
            got = tanh_flaggems(x) if args.impl == "flaggems" else torch.tanh(x)

        atol, rtol = TOLERANCE[item["dtype"]]
        status = "PASS"
        detail = None
        try:
            torch.testing.assert_close(got, expected, atol=atol, rtol=rtol,
                                       equal_nan=True)
            if item["tag"] == "special":
                assert torch.equal(torch.isnan(got), torch.isnan(expected)), \
                    "NaN positions differ"
                assert torch.equal(torch.isinf(got), torch.isinf(expected)), \
                    "Inf positions differ"
                zero = expected == 0
                assert torch.equal(torch.signbit(got[zero]),
                                   torch.signbit(expected[zero])), \
                    "signed-zero signbit differs"
        except (AssertionError, RuntimeError) as exc:
            status = "FAIL"
            detail = str(exc).splitlines()[0]
        finite = torch.isfinite(expected.float())
        error = 0.0 if not bool(finite.any()) else float(
            (got.float()[finite] - expected.float()[finite]).abs().max())
        worst = max(worst, error)
        passed += status == "PASS"
        records.append({"file": item["file"], "tag": item["tag"],
                        "dtype": item["dtype"], "max_abs": error,
                        "status": status, "detail": detail})
    result = {"ok": passed == len(records), "impl": args.impl,
              "profile": profile.name,
              "device": device, "passed": passed, "total": len(records),
              "worst_max_abs": worst, "items": records}
    if args.per_item:
        Path(args.per_item).write_text(json.dumps(
            result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "items"},
                     ensure_ascii=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
