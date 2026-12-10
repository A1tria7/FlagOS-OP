#!/usr/bin/env python3
"""spmm 一键编排: 三层测试一次跑完 + 性能回归用例入口。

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

    profile = load_profile(sys.argv[1] if len(sys.argv) > 1 else "thead-ppu")
    print(f"[spmm] {profile.summary()}")

    import importlib.util

    def _load(name):
        p = OP_DIR / "test" / f"{name}_level.py"
        spec = importlib.util.spec_from_file_location(f"spmm_{name}", p)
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
        raise SystemExit("[spmm] 存在失败层级")
    print("\n[spmm] 三层全绿。原生缺口取证: probes/thead_dense_p0_probe.json")
    print("  python3 script/gen_golden.py --device cpu")


def _load_by_path(rel: str, entry: str):
    import importlib.util
    p = OP_DIR / rel
    key = "spmm_" + rel.replace("/", "_")[:-3]
    spec = importlib.util.spec_from_file_location(key, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, entry)


def _ref_device(p):
    """fp64 reference 执行设备：仅 NPU profile 回退 CPU（fp64 组合不可用）"""
    if str(getattr(p, "torch_device", "")).startswith("npu"):
        return "cpu"
    return p.torch_device



def _load_platform():
    """按本算子目录解析 kernel.platform（registry 每 provider 前把该
    OP_DIR 移到 sys.path[0]；测试经 monkeypatch 本函数注入替身 facade）。"""
    from kernel import platform as _platform
    return _platform


def perf_cases(profile):
    from common.perf import PerfCase

    def make(fn):
        def _make(p):
            import torch
            m, k, n, dens = 8192, 64, 64, 0.01
            # native（交付实现）在 profile 设备执行；reference 为 fp64
            # 判卷标准——仅 NPU 不支持 fp64 组合（index_add Double/Float
            # 不匹配）时放 CPU（同环境复跑同配置，基线自洽）；
            # thead/p800 继续在原配置设备执行（复审 #78 门禁轮问题 3）
            is_ref = getattr(fn, "__name__", "") == "spmm_reference"
            dev = _ref_device(p) if is_ref else p.torch_device
            dense = torch.rand(m, k, device=dev) * (torch.rand(
                m, k, device=dev) < dens)
            a = dense.to_sparse_csr()
            b = torch.randn(k, n, device=dev)
            return lambda: fn(a, b)
        return _make

    def gf(t):
        return {"GFLOPS": 2 * 8192 * 64 * 0.01 * 64 / t / 1e6}

    spmm_reference = _load_by_path("reference.py", "spmm_reference")
    # native = 各 profile 的交付实现（thead-ppu/p800/ascend910 经
    # kernel.platform facade 选择; 未知 profile 回落 thead, 行为不变）
    _platform = _load_platform()
    _native_fn = _platform.backend_fn(_platform.get_backend(
        getattr(profile, "name", None) or "thead-ppu"), "spmm")


    return [
        PerfCase("ops.spmm.index_add", group="ops", level="kernel",
                 make_fn=make(_native_fn), derived=gf),
        PerfCase("ops.spmm.reference", group="ops", level="kernel",
                 make_fn=make(spmm_reference), derived=gf),
    ]


if __name__ == "__main__":
    main()
