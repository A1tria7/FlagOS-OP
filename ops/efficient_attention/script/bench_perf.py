#!/usr/bin/env python3
"""efficient_attention 性能测试: 短采样 + 同步（issue #73 模板补齐）。

口径: warmup 20 + iters ≤100（#10）· torch.npu.synchronize · 实现/底层路径分列。
对照栏:
  - a1        = 本交付六返回值入口（A1 组装 → FlagGems 四返回值）
  - flaggems4 = 底层 FlagGems `_scaled_dot_product_efficient_attention`
                （四返回值路径, 单列名称）
  - native    = 原生 `aten::_efficient_attention_forward`——本镜像
                **NotImplementedError**（CPU fallback 缺口, 照实记录）

用法:
  python3 script/bench_perf.py --device npu:0 \
      --json-out reports/perf_efficient_attention_ascend910.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys_path = HERE
import sys  # noqa: E402

sys.path.insert(0, str(sys_path))
sys.path.insert(0, str(sys_path.parent.parent))

CASE = (2, 64, 4, 32)   # B,S,H,D（探针 a1_registered 同 shape）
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
        torch.cuda.synchronize(dev)


def _native_eff(q, k, v):
    """原生六返回值入口直调（测试经 monkeypatch 本函数注入异常）。"""
    return torch.ops.aten._efficient_attention_forward.default(
        q, k, v, None, None, None, None, None, 0.0, 0, True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    dev = torch.device(args.device)
    if dev.type == "npu":
        torch.npu.set_device(dev)

    eaf_mod = _load("effattn_kernel", "kernel/ascend910.py")
    from flag_gems.ops._scaled_dot_product_efficient_attention import (
        _scaled_dot_product_efficient_attention as fg_eff4)

    rows = []
    required_failures = []   # 必测项（a1/flaggems4）失败记录——决定退出码
    for dt in DTYPES:
        B, S, H, D = CASE
        q = torch.randn(B, S, H, D, device=dev, dtype=dt)
        k = torch.randn(B, S, H, D, device=dev, dtype=dt)
        v = torch.randn(B, S, H, D, device=dev, dtype=dt)
        nbytes = q.numel() * q.element_size() * 4   # Q/K/V 读 + out 写
        row = {"dtype": str(dt).replace("torch.", ""),
               "shape": [B, S, H, D]}
        impls = {
            "a1": lambda: eaf_mod.efficient_attention_forward(
                q, k, v, None, None, None, None, None, 0.0, 0, True),
            "flaggems4": lambda: fg_eff4(
                q.transpose(1, 2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(), None, True, 0.0, False),
            "native": lambda: _native_eff(q, k, v),
        }
        for name, fn in impls.items():
            try:
                t_ms = _bench(fn, dev=dev)
                row[f"{name}_ms"] = round(t_ms, 4)
                row[f"{name}_GBps"] = round(nbytes / t_ms / 1e6, 2)
            except Exception as e:  # noqa: BLE001
                row[f"{name}_ms"] = None
                err = (f"{type(e).__name__}: {str(e)[:100]}")
                row[f"{name}_error"] = err
                # 豁免收窄（复审 #83 二轮）: 仅 native 的已知缺实现
                # 异常不计入必测失败; 其余异常（含 native 的其他
                # RuntimeError）保留并使命令退出非零
                known_native_gap = (
                    name == "native" and isinstance(e, NotImplementedError))
                if not known_native_gap:
                    required_failures.append(f"{dt}/{name}: {err}")
        rows.append(row)
        print(row)

    result = {"op": "efficient_attention", "device": str(dev),
              "device_name": torch.npu.get_device_name(dev),
              "method": "warmup20+iters100+synchronize",
              "impl_note": ("a1 = 本交付六返回值入口; flaggems4 = 底层 "
                            "FlagGems 四返回值路径（单列）; native = "
                            "原生六返回值入口（本镜像 NotImplementedError, "
                            "照实记录）"),
              "rows": rows}
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(f"saved -> {out}")
    if required_failures:
        print("[bench-perf] 必测项失败:")
        for f in required_failures:
            print(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
