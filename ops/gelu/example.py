#!/usr/bin/env python3
"""gelu 一键编排: 三层测试一次跑完 + 性能回归用例入口。

运行: python3 example.py [设备profile名]
（目录名 test/ 与标准库 test 包同名，故按路径加载规避导入遮蔽）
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

    profile = load_profile(sys.argv[1] if len(sys.argv) > 1 else "thead-ppu")
    print(f"[gelu] {profile.summary()}")

    import importlib.util

    def _load(name):
        p = OP_DIR / "test" / f"{name}_level.py"
        spec = importlib.util.spec_from_file_location(f"gelu_{name}", p)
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
        raise SystemExit("[gelu] 存在失败层级")
    print("\n[gelu] 三层全绿。黄金与分项:")
    print("  python3 script/gen_golden.py --device cpu")
    print("  python3 script/check_accuracy.py --impl triton --device "
          + profile.torch_device)


def _load_by_path(rel: str, entry: str):
    """按显式路径加载本算子模块（perf_registry 多提供者防 sys.modules 串味）。"""
    import importlib.util
    p = OP_DIR / rel
    key = "gelu_" + rel.replace("/", "_")[:-3]
    spec = importlib.util.spec_from_file_location(key, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, entry)


def _select_impls(profile):
    """(triton_case_fn, native_case_fn) 按已支持平台显式选择。

    - thead-ppu: 自研 Triton（kernel/triton_level.py）+ thead_ppu 委托
    - ascend910: FlagGems CANN 修复实现（ascend910.gelu_triton）+ 原生
      F.gelu（ascend910.gelu_native）
    其余平台返回 None（perf 用例跳过）。
    """
    pname = getattr(profile, "name", None)
    if pname in ("ascend910", "ascend"):
        _asc = _load_platform().get_backend("ascend910")
        return _asc.gelu_triton, _asc.gelu_native
    if pname in ("thead-ppu", "thead", "ppu", "thead-ppu-zw810e"):
        return (_load_by_path("kernel/triton_level.py", "gelu_triton"),
                _load_by_path("kernel/thead_ppu.py", "gelu_ppu"))
    return None


def _load_platform():
    """按本算子目录解析 kernel.platform（测试可 monkeypatch 注入替身）。"""
    from kernel import platform as _platform
    return _platform


def perf_cases(profile):
    """性能回归用例——挂入 common/perf_registry.py 的 PROVIDERS。"""
    from common.perf import PerfCase

    def make(fn):
        def _make(p):
            import torch
            x = torch.randn(8192, 8192, dtype=torch.float16,
                            device=p.torch_device) * 2
            return lambda: fn(x, "tanh")
        return _make

    def bw(t):
        return {"GBps": 8192 * 8192 * 2 * 2 / t / 1e6}

    gelu_torch = _load_by_path("kernel/torch_level.py", "gelu_torch")
    gelu_reference = _load_by_path("reference.py", "gelu_reference")
    impls = _select_impls(profile)
    if impls is None:
        # 复审 #78 门禁轮问题 2: 仅已支持平台提供 perf 用例；p800 等
        # 其他平台不回落 thead（避免 P800 选到 PPU 实现），直接跳过
        return []

    gelu_triton, gelu_ppu = impls

    return [
        PerfCase("ops.gelu.triton", group="ops", level="kernel",
                 make_fn=make(gelu_triton), derived=bw),
        PerfCase("ops.gelu.native", group="ops", level="kernel",
                 make_fn=make(gelu_ppu), derived=bw),
        PerfCase("ops.gelu.torch", group="ops", level="kernel",
                 make_fn=make(gelu_torch), derived=bw),
        PerfCase("ops.gelu.reference", group="ops", level="kernel",
                 make_fn=make(gelu_reference), derived=bw),
    ]


if __name__ == "__main__":
    main()
