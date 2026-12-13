#!/usr/bin/env python3
"""GELU 性能矩阵：每个 shape/dtype/mode/impl 使用独立子进程。

独立进程避免编译缓存、路由环境变量和设备状态在案例之间串扰。默认保留
#68 原有 shape；``--suite pr77`` 复现 #77 的 72 项矩阵形状，
``--suite merged`` 合并两组形状。每个子进程仍使用 warmup、同步和短循环。

示例（#77 口径，4 shape × 3 dtype × 2 mode × 3 impl = 72）::

    python3 ops/gelu/script/bench_perf.py \
      --profile p800-kunlunxin --device cuda:0 --suite pr77 \
      --modes none,tanh --impls triton,flaggems,native \
      --json-out ops/gelu/reports/perf_gelu_p800-pr77-shapes.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
SENTINEL = "__FLAGOS_GELU_CASE__="

CORE_CASES = (
    ("square_4096", (4096, 4096)),
    ("square_8192", (8192, 8192)),
    ("tail_5000", (1, 5000)),
    ("row_128x5120", (128, 5120)),
)
PR77_CASES = (
    ("tail_hidden", (1, 14336)),
    ("small_activation", (64, 1024)),
    ("transformer", (2, 64, 4096)),
    ("throughput", (2048, 2048)),
)
DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
MODES = ("none", "tanh")
IMPLS = ("triton", "flaggems", "native", "torch", "reference")


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, HERE / path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_csv(value: str, allowed: tuple[str, ...], label: str) -> list[str]:
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError(f"{label} must not be empty")
    unknown = [item for item in items if item not in allowed]
    if unknown:
        raise ValueError(f"unsupported {label}: {unknown}; allowed={list(allowed)}")
    if len(items) != len(set(items)):
        raise ValueError(f"duplicate {label}: {items}")
    return items


def _suite_cases(name: str) -> tuple[tuple[str, tuple[int, ...]], ...]:
    if name == "core":
        return CORE_CASES
    if name == "pr77":
        return PR77_CASES
    if name == "merged":
        return CORE_CASES + PR77_CASES
    raise ValueError(f"unknown suite: {name}")


def _sync(dev) -> None:
    dtype = getattr(dev, "type", str(dev))
    if dtype == "npu":
        torch.npu.synchronize(dev)
    elif dtype == "cuda":
        torch.cuda.synchronize(dev)


def _bench(fn, warmup: int, iters: int, dev=None) -> float:
    for _ in range(warmup):
        fn()
    _sync(dev)
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(dev)
    return (time.perf_counter() - start) / iters * 1000.0


def _child_record(args: argparse.Namespace) -> dict:
    shape = tuple(int(v) for v in args.shape.split(","))
    dtype = DTYPES[args.dtype]
    torch.manual_seed(args.seed)
    try:
        torch.cuda.manual_seed_all(args.seed)
    except Exception:
        pass

    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent.parent))
    from _profile import load_profile
    from kernel import platform as platform_facade

    profile = load_profile(args.profile)
    backend = platform_facade.get_backend(profile.name)
    device = torch.device(args.device)
    if device.type == "npu":
        torch.npu.set_device(device)
    else:
        torch.cuda.set_device(device)
    x = (torch.randn(*shape, dtype=torch.float32, device=device) * 2).to(dtype)

    # 平台感知解析（rebase 并入 main 侧 #72 口径）: ascend 的 triton 行 =
    # ascend910.gelu_triton 组合本体; 其余平台走 facade 路由入口
    # （thead→triton_level; p800→双实现路由, GELU_P800_IMPL 可切）。
    if args.impl == "triton":
        os.environ["GELU_P800_IMPL"] = "triton"
        if profile.name == "ascend910":
            fn = lambda: backend.gelu_triton(x, args.approximate)
        else:
            fn = lambda: backend.gelu(x, args.approximate)
    elif args.impl == "flaggems":
        import flag_gems

        fn = lambda: flag_gems.gelu(x, approximate=args.approximate)
    elif args.impl == "native":
        if profile.name == "ascend910":
            native_fn = backend.gelu_native
            fn = lambda: native_fn(x, args.approximate)
        else:
            fn = lambda: torch.nn.functional.gelu(
                x, approximate=args.approximate)
    elif args.impl == "torch":
        torch_mod = _load("gelu_torch_bench", "kernel/torch_level.py")
        fn = lambda: torch_mod.gelu_torch(x, args.approximate)
    else:
        ref_mod = _load("gelu_reference_bench", "reference.py")
        fn = lambda: ref_mod.gelu_reference(x, args.approximate)

    latency_ms = _bench(fn, args.warmup, args.iters, dev=device)
    nbytes = x.numel() * x.element_size() * 2
    return {
        "impl": args.impl,
        "shape": list(shape),
        "numel": x.numel(),
        "dtype": args.dtype,
        "approximate": args.approximate,
        "latency_ms": round(latency_ms, 6),
        "GBps": round(nbytes / latency_ms / 1e6, 3),
        "warmup": args.warmup,
        "iters": args.iters,
        "seed": args.seed,
        "case": args.case_name,
        "profile": profile.name,
        "device": str(device),
        "device_name": (torch.cuda.get_device_name(device)
                      if device.type == "cuda"
                      else torch.npu.get_device_name(device)),
    }


def _child_command(args: argparse.Namespace, case_name: str,
                   shape: tuple[int, ...], dtype: str,
                   approximate: str, impl: str) -> list[str]:
    command = [
        sys.executable, str(SCRIPT), "--child",
        "--device", args.device,
        "--case-name", case_name,
        "--shape", ",".join(str(v) for v in shape),
        "--dtype", dtype,
        "--approximate", approximate,
        "--impl", impl,
        "--warmup", str(args.warmup),
        "--iters", str(args.iters),
        "--seed", str(args.seed),
    ]
    if args.profile:
        command.extend(("--profile", args.profile))
    return command


def _extract_record(stdout: str) -> dict:
    matches = [line[len(SENTINEL):] for line in stdout.splitlines()
               if line.startswith(SENTINEL)]
    if len(matches) != 1:
        raise ValueError(f"expected one case record, got {len(matches)}")
    payload = json.loads(matches[0])
    if not isinstance(payload, dict):
        raise ValueError("case record must be an object")
    return payload


def _run_isolated(args: argparse.Namespace) -> tuple[list[dict], int]:
    modes = _parse_csv(args.modes, MODES, "modes")
    impls = _parse_csv(args.impls, IMPLS, "impls")
    records: list[dict] = []
    failures = 0
    plan = [
        (case_name, shape, dtype, mode, impl)
        for case_name, shape in _suite_cases(args.suite)
        for dtype in DTYPES
        for mode in modes
        for impl in impls
    ]
    for index, (case_name, shape, dtype, mode, impl) in enumerate(plan, 1):
        print(f"[{index:03d}/{len(plan):03d}] "
              f"{case_name} {dtype} {mode} {impl}", flush=True)
        cmd = _child_command(args, case_name, shape, dtype, mode, impl)
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=args.case_timeout,
                env=os.environ.copy(), check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"child rc={proc.returncode}; stderr={proc.stderr[-500:]}")
            record = _extract_record(proc.stdout)
        except Exception as exc:
            failures += 1
            record = {
                "impl": impl,
                "shape": list(shape),
                "dtype": dtype,
                "approximate": mode,
                "case": case_name,
                "error": repr(exc)[:1000],
            }
        records.append(record)
        print(record, flush=True)
    return records, failures


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", default=None,
        help="缺省自动探测；P800 复测显式传 p800-kunlunxin")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--suite", choices=("core", "pr77", "merged"),
                        default="core")
    parser.add_argument("--modes", default="tanh")
    parser.add_argument("--impls", default="triton,native,torch,reference")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--case-timeout", type=int, default=300)
    parser.add_argument("--json-out")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case-name", default="case", help=argparse.SUPPRESS)
    parser.add_argument("--shape", default="1", help=argparse.SUPPRESS)
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="float16",
                        help=argparse.SUPPRESS)
    parser.add_argument("--approximate", choices=MODES, default="tanh",
                        help=argparse.SUPPRESS)
    parser.add_argument("--impl", choices=IMPLS, default="native",
                        help=argparse.SUPPRESS)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.warmup < 0 or args.iters <= 0 or args.case_timeout <= 0:
        raise SystemExit("warmup >= 0, iters > 0 and case-timeout > 0 required")
    if args.child:
        print(SENTINEL + json.dumps(
            _child_record(args), ensure_ascii=False, sort_keys=True))
        return 0

    records, failures = _run_isolated(args)
    result = {
        "schema": 2,
        "operator": "aten.gelu",
        "profile": args.profile,
        "suite": args.suite,
        "isolated_subprocess_per_case": True,
        "method": f"warmup{args.warmup}+iters{args.iters}+synchronize",
        "modes": _parse_csv(args.modes, MODES, "modes"),
        "impls": _parse_csv(args.impls, IMPLS, "impls"),
        "records": records,
        "failures": failures,
    }