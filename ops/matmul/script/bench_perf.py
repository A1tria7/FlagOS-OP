#!/usr/bin/env python3
"""matmul 性能测试: 短采样 + 同步（issue #55 交付要求 4）。

昆仑芯现场对照 Native / Triton / 可用 FlagGems。PPU 保持既有测量入口。
用法: python3 script/bench_perf.py --device cuda:6 --json-out reports/perf_matmul_thead-ppu.json
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import subprocess
import sys
import json
import os
import random
from statistics import median
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CASES = [(4096, 4096), (8192, 8192), (4096, 11008)]
sys.path.insert(0, str(HERE.parent.parent))


def _p800_row(case, dtype, seed, impl, direction, device, blocks, native_backward_single_thread):
    import torch
    from ops.matmul.script.perf_common import prepare

    block_means = []
    single_thread = native_backward_single_thread and (impl, direction) == ("native", "backward")
    threading = torch.autograd.set_multithreading_enabled(False) if single_thread else nullcontext()
    with threading:
        call, info = prepare(case, dtype, seed, impl, direction, device)
        for _ in range(blocks):
            for _ in range(20):
                call()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(100):
                call()
            torch.cuda.synchronize(device)
            block_means.append((time.perf_counter() - t0) / 100 * 1000)
    latency_ms = median(block_means)
    return {"shape_a": case["a_shape"], "shape_b": case["b_shape"],
            "case": case["name"], "dtype": dtype, "seed": seed, "impl": impl,
            "direction": direction, "latency_ms": latency_ms,
            "TFLOPS": info["flops"] / latency_ms / 1e9,
            "max_check_error": info["max_check_error"], "block_means_ms": block_means}


def _p800_bench(args, profile):
    from importlib import metadata
    from ops.matmul.script.perf_common import flaggems_entry, workloads

    cases = list(workloads())
    if args._case:
        import torch

        if args.cpu_affinity is not None:
            os.sched_setaffinity(0, {args.cpu_affinity})
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        name, dtype, direction, impl = args._case
        case, _, seed = next(row for row in cases if row[0]["name"] == name and row[1] == dtype)
        try:
            row = _p800_row(case, dtype, seed, impl, direction, profile.torch_device,
                            args.blocks, args.native_backward_single_thread)
        except Exception as exc:
            row = {"case": name, "dtype": dtype, "impl": impl, "direction": direction,
                   "error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(row), flush=True)
        return 0

    jobs = [
        (case, dtype, seed, direction, impl)
        for case, dtype, seed in cases
        for direction in ("forward", "backward")
        for impl in args.impl
        if (impl != "flaggems" or (direction == "forward" and flaggems_entry(case)))
        and any(pattern in f"{case['name']}.{dtype}.{direction}.{impl}"
                for pattern in (args.pattern or [""]))
    ]
    if args.order_seed is not None:
        random.Random(args.order_seed).shuffle(jobs)
    child_env = dict(os.environ, FLAGOS_A1_ATEN_INJECT="0", FLAGOS_TEMPLATES_A1_INJECT="0",
                     USE_FLAGGEMS="0")
    rows = []
    for case, dtype, seed, direction, impl in jobs:
        name = case["name"]
        cmd = [sys.executable, str(Path(__file__).resolve()), "--profile", profile.name,
               "--device", profile.torch_device, "--blocks", str(args.blocks),
               "--_case", name, dtype, direction, impl]
        if args.cpu_affinity is not None:
            cmd += ["--cpu-affinity", str(args.cpu_affinity)]
        if args.native_backward_single_thread:
            cmd += ["--native-backward-single-thread"]
        try:
            child = subprocess.run(cmd, text=True, capture_output=True, timeout=120, env=child_env)
            if child.returncode:
                row = {"error": (child.stderr or child.stdout).strip()[-2000:]
                       or f"child exited with code {child.returncode}"}
            else:
                row = json.loads(child.stdout.rstrip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            row = {"error": "child returned no valid measurement"}
        except subprocess.TimeoutExpired:
            row = {"error": "case timeout after 120 seconds"}
        rows.append({"case": name, "dtype": dtype, "direction": direction, "impl": impl,
                     "shape_a": case["a_shape"], "shape_b": case["b_shape"], "seed": seed, **row})
        print(".".join((name, dtype, direction, impl)),
              row.get("latency_ms", row.get("error")), flush=True)
    software = {}
    for package in ("torch", "xmlir", "triton", "flag-gems"):
        try:
            software[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            software[package] = None
    comparisons = list(_comparisons(rows, flaggems_requested="flaggems" in args.impl))
    for pair in comparisons:
        speedup = pair["speedup_vs_native"]
        if speedup is not None:
            print(f"{pair['case']}.{pair['dtype']}.{pair['direction']} "
                  f"Triton vs Native: {speedup:.3f}x")
    result = {"op": "matmul", "profile": profile.name, "device": profile.torch_device,
              "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "software": software,
              "method": "median of block means; 20 warmup + 100 synchronized completed calls per block",
              "blocks": args.blocks, "order_seed": args.order_seed,
              "native_backward_single_thread": args.native_backward_single_thread,
              "cpu_affinity": args.cpu_affinity, "rows": rows,
              "comparisons": comparisons}
    _save(result, args.json_out)
    required_failed = any("error" in row and row["impl"] != "flaggems" for row in rows)
    return int(required_failed or not any("latency_ms" in row for row in rows))


def _comparisons(rows, *, flaggems_requested):
    from ops.matmul.script.perf_common import flaggems_entry

    workloads = {}
    for row in rows:
        key = (row["case"], row["dtype"], row["direction"])
        workloads.setdefault(key, {})[row["impl"]] = row
    for key, paths in sorted(workloads.items()):
        row = next(iter(paths.values()))
        comparison = {field: row[field] for field in
                      ("case", "dtype", "direction", "shape_a", "shape_b", "seed")}
        comparison.update({f"{impl}_ms": paths.get(impl, {}).get("latency_ms")
                           for impl in ("native", "triton", "flaggems")})
        native, triton, gems = (comparison[f"{impl}_ms"] for impl in ("native", "triton", "flaggems"))
        comparison["speedup_vs_native"] = native / triton if native and triton else None
        comparison["speedup_vs_flaggems"] = gems / triton if gems and triton else None
        gem_error = paths.get("flaggems", {}).get("error")
        if gem_error:
            comparison["flaggems_status"] = "error"
        elif gems is not None:
            comparison["flaggems_status"] = "ok"
        elif flaggems_requested and (key[2] == "backward" or flaggems_entry({
            "a_shape": row["shape_a"], "b_shape": row["shape_b"],
        }) is None):
            comparison["flaggems_status"] = "no_equivalent_entry"
        else:
            comparison["flaggems_status"] = "not_measured"
        yield comparison


def _save(result, output):
    if output:
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print("saved ->", out)


def _bench(fn, warmup=20, iters=100):
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default="thead-ppu")
    ap.add_argument("--device")
    ap.add_argument("--pattern", action="append", help="case ID substring (repeatable)")
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--cpu-affinity", type=int, help="CPU core for isolated P800 samples")
    ap.add_argument("--native-backward-single-thread", action="store_true",
                    help="disable autograd multithreading only in P800 native backward samples")
    ap.add_argument("--order-seed", type=int, help="shuffle execution order reproducibly")
    ap.add_argument("--impl", nargs="+", choices=("native", "triton", "flaggems"),
                    default=["native", "triton", "flaggems"])
    ap.add_argument("--_case", nargs=4, help=argparse.SUPPRESS)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    if args.blocks < 1:
        ap.error("--blocks must be positive")
    if args.cpu_affinity is not None and args.cpu_affinity not in os.sched_getaffinity(0):
        ap.error("--cpu-affinity must be a CPU allowed for this process")
    from ops.matmul._profile import load_profile
    profile = load_profile(args.profile)
    if args.device:
        profile.torch_device = args.device
    if profile.vendor == "kunlunxin":
        return _p800_bench(args, profile)
    if profile.vendor != "thead":
        ap.error(f"no performance backend for {profile.name}")

    import torch
    from ops.matmul.kernel import thead_ppu as ppu_mod
    from ops.matmul.reference import matmul_reference

    dev = torch.device(profile.torch_device)
    torch.cuda.set_device(dev)

    rows = []
    for m, k in CASES:
        for dt in (torch.float16, torch.bfloat16, torch.float32):
            a = torch.randn(m, k, dtype=dt, device=dev)
            b = torch.randn(k, m, dtype=dt, device=dev)
            flops = 2 * m * k * m
            impls = {
                "native_impl": lambda: ppu_mod.matmul_ppu(a, b),
                "native_direct": lambda: torch.matmul(a, b),
                "reference": lambda: matmul_reference(a, b),
            }
            row = {"M": m, "K": k, "N": m, "dtype": str(dt).replace("torch.", "")}
            for name, fn in impls.items():
                try:
                    t_ms = _bench(fn)
                    row[f"{name}_ms"] = round(t_ms, 4)
                    row[f"{name}_TFLOPS"] = round(flops / t_ms / 1e9, 2)
                except Exception as e:
                    row[f"{name}_ms"] = None
                    row[f"{name}_error"] = repr(e)[:120]
            rows.append(row)
            print(row)

    result = {"op": "matmul", "device": str(dev),
              "device_name": torch.cuda.get_device_name(dev),
              "method": "warmup20+iters100+synchronize", "rows": rows}
    _save(result, args.json_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
