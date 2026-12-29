#!/usr/bin/env python3
"""copy_ 一键编排: 三层测试一次跑完 + 性能回归用例入口。"""
from __future__ import annotations

import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parent
ROOT = OP_DIR.parent.parent
sys.path.insert(0, str(OP_DIR))
sys.path.insert(0, str(ROOT))


def main() -> None:
    from common.device import load_profile

    profile = load_profile(sys.argv[1] if len(sys.argv) > 1 else "cambricon")
    print(f"[copy_] {profile.summary()}")

    import importlib.util

    def _load(name):
        p = OP_DIR / "test" / f"{name}_level.py"
        spec = importlib.util.spec_from_file_location(f"copy_{name}", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    all_ok = True
    for label, name in [("1/3 算子库层", "kernel"),
                        ("2/3 框架层", "op"),
                        ("3/3 应用层", "framework")]:
        print("\n" + "-" * 60)
        print(f"Stage {label}")
        print("-" * 60)
        r = _load(name).run(profile)
        ok = r.get("ok", False) if isinstance(r, dict) else bool(r)
        all_ok = all_ok and ok
        print(f"  => {label} {'PASS' if ok else 'FAIL'}  {r}")
    if not all_ok:
        raise SystemExit("[copy_] 存在失败层级")
    print("\n[copy_] 三层全绿。")


def _load_by_path(rel: str, entry: str):
    import importlib.util
    p = OP_DIR / rel
    key = "copy_" + rel.replace("/", "_")[:-3]
    spec = importlib.util.spec_from_file_location(key, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, entry)


def perf_cases(profile):
    from common.perf import PerfCase

    def make(fn):
        def _make(p):
            import torch
            if str(p.torch_device).startswith("npu"):
                import torch_npu  # noqa: F401
            dst = torch.empty(8192, 8192, dtype=torch.float32,
                              device=p.torch_device)
            src = torch.randn(8192, 8192, dtype=torch.float32,
                              device=p.torch_device)
            return lambda: fn(dst, src)
        return _make

    def bw(t):
        return {"GBps": 8192 * 8192 * 4 * 2 / t / 1e6}

    triton = _load_by_path("kernel/triton_level.py", "copy_triton")
    torch_fn = _load_by_path("kernel/torch_level.py", "copy_torch")
    ref = _load_by_path("reference.py", "copy_reference")
    return [
        PerfCase("ops.copy_.triton", group="ops", level="kernel",
                 make_fn=make(triton), derived=bw),
        PerfCase("ops.copy_.torch", group="ops", level="kernel",
                 make_fn=make(torch_fn)),
        PerfCase("ops.copy_.reference", group="ops", level="kernel",
                 make_fn=make(ref)),
    ]


if __name__ == "__main__":
    main()
