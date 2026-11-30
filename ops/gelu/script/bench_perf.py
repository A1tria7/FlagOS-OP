#!/usr/bin/env python3
"""gelu 性能测试: 短采样 + 同步 + 独立口径（issue #55 交付要求 4）。

口径（docs/acceptance.md 性能测量口径）:
  - warmup 20 + iters ≤100（#10 分配器陷阱: 不用长循环）
  - 计时区段前后 synchronize（防假异步计时）
  - 四方对照: 自研 triton / 原生 native / torch 级 / fp32 reference
    （原生/reference 参与对照, 输出设备执行时间与 GBps）

用法:
  python3 script/bench_perf.py --device cuda:6 \
      --json-out reports/perf_fp16_thead-ppu.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
SHAPES = [(4096, 4096), (8192, 8192), (1, 5000), (128, 5120)]
DTYPES = [torch.float16, torch.bfloat16, torch.float32]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, HERE / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bench(fn, warmup=20, iters=100, dev=None):
    for _ in range(warmup):
        fn()
    _sync(dev)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(dev)
    return (time.perf_counter() - t0) / iters * 1000


def _sync(dev):
    dtype = getattr(dev, "type", str(dev))
    if dtype == "npu":
        torch.npu.synchronize(dev)
    elif dtype == "cuda":
        torch.cuda.synchronize(dev)  # ms


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda:6")
    ap.add_argument("--profile", default=None,
                    help="thead-ppu / ascend910 / p800-kunlunxin（缺省自动探测）")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    dev = torch.device(args.device)
    if dev.type == "npu":
        torch.npu.set_device(dev)
        triton_mod = _load("gelu_triton", "kernel/ascend910.py")
        ppu_mod = triton_mod
        torch_mod = triton_mod
    else:
        torch.cuda.set_device(dev)
        from _profile import load_profile
        from kernel import platform as pf
        profile_name = load_profile(args.profile).name
        if profile_name == "p800-kunlunxin":
            # p800: triton 行 = facade 双实现路由入口（GELU_P800_IMPL 可切）,
            # native 行 = 厂商 aten gelu（kernel._fallback 同路径, 经原生
            # redispatch 取证, probes/p800_dense_sparse_report.md §2.5）
            backend = pf.get_backend(profile_name)
            from kernel.p800_kunlunxin import _fallback as _p800_native
            triton_fn = lambda xx: backend.gelu(xx, "tanh")  # noqa: E731
            native_fn = lambda xx: _p800_native(xx, "tanh")  # noqa: E731
        else:
            triton_mod = _load("gelu_triton", "kernel/triton_level.py")
            ppu_mod = _load("gelu_ppu", "kernel/thead_ppu.py")
            triton_fn = lambda xx: triton_mod.gelu_triton(xx, "tanh")  # noqa: E731
            native_fn = lambda xx: ppu_mod.gelu_ppu(xx, "tanh")  # noqa: E731
        torch_mod = _load("gelu_torch", "kernel/torch_level.py")
    ref_mod = _load("gelu_reference", "reference.py")

    impls = {
        "triton": lambda x: triton_fn(x),
        "native": lambda x: native_fn(x),
        "torch": lambda x: torch_mod.gelu_torch(x, "tanh"),
        "reference": lambda x: ref_mod.gelu_reference(x, "tanh"),
    }

    rows = []
    for shape in SHAPES:
        for dt in DTYPES:
            x = (torch.randn(*shape, dtype=torch.float32, device=dev) * 2
                 ).to(dt)
            nbytes = x.numel() * x.element_size() * 2  # 读 + 写
            row = {"shape": list(shape), "dtype": str(dt).replace("torch.", "")}
            for name, fn in impls.items():
                try:
                    t_ms = _bench(lambda: fn(x), dev=dev)
                    row[f"{name}_ms"] = round(t_ms, 4)
                    row[f"{name}_GBps"] = round(nbytes / t_ms / 1e6, 2)
                except Exception as e:  # 对照路径缺栈时记缺证不静默
                    row[f"{name}_ms"] = None
                    row[f"{name}_error"] = repr(e)[:120]
            if row.get("native_ms") and row.get("triton_ms"):
                row["triton_vs_native"] = round(
                    row["native_ms"] / row["triton_ms"], 3)
            rows.append(row)
            print(row)

    result = {"op": "gelu", "device": str(dev),
              "device_name": (torch.cuda.get_device_name(dev)
                              if dev.type == "cuda"
                              else torch.npu.get_device_name(dev)),
              "method": "warmup20+iters100+synchronize, tanh mode",
              "rows": rows}
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"saved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
