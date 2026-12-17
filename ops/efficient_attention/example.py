#!/usr/bin/env python3
"""efficient_attention 一键编排: 三层测试一次跑完。

运行: python3 example.py [设备profile名]
"""
from __future__ import annotations

import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parent
ROOT = OP_DIR.parent.parent
sys.path.insert(0, str(OP_DIR))
sys.path.insert(0, str(ROOT))


def main() -> None:
    from _profile import load_profile

    profile = load_profile(sys.argv[1] if len(sys.argv) > 1 else "ascend910")
    print(f"[efficient_attention] {profile.summary()}")

    import importlib.util

    def _load(name):
        p = OP_DIR / "test" / f"{name}_level.py"
        spec = importlib.util.spec_from_file_location(
            f"efficient_attention_{name}", p)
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
        print(r)
    print("\n[efficient_attention] 三层:", "PASS" if all_ok else "FAIL")
    raise SystemExit(0 if all_ok else 1)


def perf_cases(profile):
    """中央 perf 用例——仅 ascend910（复审 #81 第 3 点：其他平台显式
    跳过，避免执行函数固定导入 ascend kernel 的用例在别的 profile 被选中）。"""
    if getattr(profile, "name", None) not in ("ascend910", "ascend"):
        return []
    from common.perf import PerfCase

    def make(p):
        import torch
        B, S, H, D = 2, 64, 4, 32
        q = torch.randn(B, S, H, D, device=p.torch_device,
                        dtype=torch.float16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        from kernel.ascend910 import efficient_attention_forward as eaf
        return lambda: eaf(q, k, v, None, None, None, None, None, 0.0, 0,
                           True)

    return [PerfCase("ops.efficient_attention.a1", group="ops",
                     level="kernel", make_fn=make)]


if __name__ == "__main__":
    main()
