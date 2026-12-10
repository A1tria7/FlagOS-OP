#!/usr/bin/env python3
"""matmul 一键编排: 三层测试一次跑完 + 性能回归用例入口。

运行: python3 example.py [设备profile名 | cpu]
"""
from __future__ import annotations

import argparse
from importlib import import_module
import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parent
ROOT = OP_DIR.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    from ops.matmul._profile import load_profile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?")
    parser.add_argument("--all", action="store_true",
                        help="auto-detect the platform when no profile is given")
    args = parser.parse_args()
    profile = load_profile(args.profile or (None if args.all else "thead-ppu"))
    if profile.vendor == "cpu":
        from ops.matmul.test.compatibility import run

        run()
        return
    print(f"[matmul] {profile.summary()}")

    all_ok = True
    for label, name in [("1/3 算子库层", "kernel"),
                        ("2/3 Op 层", "op"),
                        ("3/3 Framework 层", "framework")]:
        print("\n" + "-" * 60)
        print(f"Stage {label}")
        print("-" * 60)
        r = import_module(f"ops.matmul.test.{name}_level").run(profile)
        ok = r.get("ok", False) if isinstance(r, dict) else bool(r)
        all_ok = all_ok and ok
        print(f"  => {label} {'PASS' if ok else 'FAIL'}  {r}")

    if not all_ok:
        raise SystemExit("[matmul] 存在失败层级")
    print("\n[matmul] 三层全绿。黄金与分项:")
    print("  python3 script/gen_golden.py --device cpu")
    impl = "a1-triton" if profile.vendor == "kunlunxin" else "a1-backend"
    print(f"  python3 script/check_accuracy.py --impl {impl} --profile {profile.name}")


def perf_cases(profile):
    if profile.vendor in ("kunlunxin", "cambricon", "biren"):
        from ops.matmul.script.perf_common import perf_cases as p800_cases
        return p800_cases(profile)
    if profile.vendor == "ascend":
        from ops.matmul.kernel.ascend910 import matmul as matmul_ascend
        forward = matmul_ascend
    elif profile.vendor == "thead":
        from ops.matmul.kernel.thead_ppu import matmul_ppu
        forward = matmul_ppu
    else:
        return []

    from common.perf import PerfCase
    from ops.matmul.reference import matmul_reference

    def make(fn):
        def _make(p):
            import torch
            a = torch.randn(4096, 4096, dtype=torch.float16,
                            device=p.torch_device)
            b = torch.randn(4096, 4096, dtype=torch.float16,
                            device=p.torch_device)
            return lambda: fn(a, b)
        return _make

    def tflops(t):
        return {"TFLOPS": 2 * 4096 ** 3 / t / 1e9}

    return [
        PerfCase("ops.matmul.native", group="ops", level="kernel",
                 make_fn=make(forward), derived=tflops),
        PerfCase("ops.matmul.reference", group="ops", level="kernel",
                 make_fn=make(matmul_reference), derived=tflops),
    ]


if __name__ == "__main__":
    main()
