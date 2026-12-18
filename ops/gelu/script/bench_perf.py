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
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[3]   # 仓库根（按脚本位置定位,
                                             # 不依赖调用方 PYTHONPATH）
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

    profile = _load_profile(args.profile)
    backend = None                # 按实现惰性加载（复审 12-16 第 1 点:
                                  # native/torch/reference 不经后端, CPU
                                  # 用例不因依赖缺失连带失败）
    device = torch.device(args.device)
    if device.type == "npu":
        torch.npu.set_device(device)
    elif device.type == "cuda":
        torch.cuda.set_device(device)
    # cpu 设备无需 set_device（此前 else 分支误调 cuda.set_device →
    # CPU 环境子进程逐例 ValueError）
    x = (torch.randn(*shape, dtype=torch.float32, device=device) * 2).to(dtype)

    # 平台感知解析（rebase 并入 main 侧 #72 口径）: ascend 的 triton 行 =
    # ascend910.gelu_triton 组合本体; 其余平台走 facade 路由入口
    # （thead→triton_level; p800→双实现路由, GELU_P800_IMPL 可切）。
    if args.impl == "triton":
        os.environ["GELU_P800_IMPL"] = "triton"
        backend = _load_facade().get_backend(profile.name)
        if profile.name == "ascend910":
            fn = lambda: backend.gelu_triton(x, args.approximate)
        else:
            fn = lambda: backend.gelu(x, args.approximate)
    elif args.impl == "flaggems":
        import flag_gems

        fn = lambda: flag_gems.gelu(x, approximate=args.approximate)
    elif args.impl == "native":
        if profile.name == "ascend910":
            # 昇腾专用 native 分支（厂商组合在 NPU 侧）保留后端加载
            backend = _load_facade().get_backend(profile.name)
            native_fn = backend.gelu_native
            fn = lambda: native_fn(x, args.approximate)
        else:
            # p800/thead 的 native = 直接调 PyTorch（厂商 aten 经
            # redispatch 或 CPU 原生; 不经后端加载, 复审 12-16 第 1 点）
            fn = lambda: torch.nn.functional.gelu(
                x, approximate=args.approximate)
    elif args.impl == "torch":
        torch_mod = _load("gelu_torch_bench", "kernel/torch_level.py")
        fn = lambda: torch_mod.gelu_torch(x, args.approximate)
    else:
        ref_mod = _load("gelu_reference_bench", "reference.py")
        fn = lambda: ref_mod.gelu_reference(x, args.approximate)

    # 实际命中取证（#68 复审第 1/3 点）: 请求 triton 但后端在依赖/输入
    # 条件不满足时会 fallback——计时区间外读 backend.triton_hits() 前后
    # 差值, 按 case 记录前向实际命中; 零命中 → 标明回退原因。无探针后端
    # （thead 等）triton_fwd_hits=None、measured_impl 保持请求值, 由父
    # 进程按各自能力处理。
    measured_impl = args.impl
    fallback_reason = None
    hits_before = None
    if args.impl == "triton" and hasattr(backend, "triton_hits"):
        hits_before = dict(backend.triton_hits())
    latency_ms = _bench(fn, args.warmup, args.iters, dev=device)
    triton_fwd_hits = None
    if hits_before is not None:
        triton_fwd_hits = int(dict(backend.triton_hits()).get("fwd", 0)
                              - hits_before.get("fwd", 0))
        if triton_fwd_hits > 0:
            measured_impl = "triton"
        else:
            measured_impl = "fallback"
            fallback_reason = _triton_fallback_reason(backend, device, x)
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
                        else (torch.npu.get_device_name(device)
                              if device.type == "npu" else "cpu")),
        "triton_fwd_hits": triton_fwd_hits,
        "measured_impl": measured_impl,
        "fallback_reason": fallback_reason,
    }


def _triton_fallback_reason(backend, device, x) -> str:
    """p800 kernel ``gelu()`` 的路由回落原因逐项核对（#84 复审第 2 点）。"""
    reasons = []
    if getattr(backend, "erf", 1) is None:
        reasons.append("erf 不可用（triton 依赖缺失）")
    probes = (("_has_kunlunxin_stack", (), "栈探测失败"),
              ("_device_is_p800", (device,), "设备非 P800 呈现"),
              ("_eligible", (x,), "布局/dtype/规模不合格"))
    for probe, args_, label in probes:
        fn = getattr(backend, probe, None)
        if fn is None:
            continue
        try:
            ok = fn(*args_)
        except Exception as exc:  # 探测异常也如实记录
            reasons.append(f"{label}（探测异常: {str(exc)[:60]}）")
            continue
        if not ok:
            reasons.append(label)
    return "; ".join(reasons) or "路由条件未满足"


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


def _load_profile(profile: str | None = None):
    """父子进程共用的平台解析（ops.gelu._profile 包态导入）。

    按脚本位置定位仓库根加入 sys.path, 不依赖调用方设置 PYTHONPATH,
    也避免误导入其他算子的同名 _profile 模块（复审 12-15 P1 跟进:
    此前父进程裸 `from _profile import` 在仓库根执行即 ModuleNotFoundError）。"""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from ops.gelu._profile import load_profile
    return load_profile(profile)


def _load_facade():
    """父子进程共用的 facade 加载（同上包态口径）。"""
    from ops.gelu.kernel import platform as platform_facade
    return platform_facade


def _expected_platform(args: argparse.Namespace) -> str:
    """父进程请求 → 预期平台（显式 profile 或自动探测; load_profile 归一化
    别名并回 canonical 名）。记入汇总, 避免自动探测时汇总 profile 为空。"""
    return _load_profile(args.profile).name


def _device_key(value) -> tuple:
    """设备归一化: (类型, 序号)（缺省序号记 0）。"""
    d = torch.device(str(value))
    return (d.type, d.index if d.index is not None else 0)


def _validate_record(record: dict, case_name: str, shape: tuple,
                     dtype: str, approximate: str, impl: str,
                     expected_platform: str, expected_device: str) -> None:
    """回放记录必须与计划身份一致且 latency 为有限正数（#84 复审第 1 点:
    空对象/错身份/NaN 耗时不得计入成功）; 平台与设备必须与父进程请求
    一致（#68 复审 P2: 平台缺失/错报/设备编号错误不得计入成功）。"""
    if not isinstance(record, dict):
        raise ValueError(
            f"case record must be an object, got {type(record).__name__}")
    missing = [key for key in ("case", "shape", "dtype", "approximate",
                               "impl", "latency_ms") if key not in record]
    if missing:
        raise ValueError(f"case record 缺字段: {missing}")
    if record["case"] != case_name:
        raise ValueError(
            f"case 身份不符: 记录 {record['case']!r} != 计划 {case_name!r}")
    if list(record["shape"]) != list(shape):
        raise ValueError(
            f"shape 不符: 记录 {record['shape']!r} != 计划 {list(shape)!r}")
    for key, expect in (("dtype", dtype), ("approximate", approximate),
                        ("impl", impl)):
        if record[key] != expect:
            raise ValueError(
                f"{key} 不符: 记录 {record[key]!r} != 计划 {expect!r}")
    latency = record["latency_ms"]
    if (not isinstance(latency, (int, float)) or isinstance(latency, bool)
            or not math.isfinite(latency) or latency <= 0):
        raise ValueError(
            f"latency_ms 必须为有限正数, 记录 {latency!r}")
    # 平台核对（缺失/错报/别名未归一化均拒收）
    if record.get("profile") != expected_platform:
        raise ValueError(
            f"平台不符: 记录 {record.get('profile')!r} != 预期 "
            f"{expected_platform!r}")
    # 设备核对（类型+序号归一化; 记录缺设备或编号错均拒收）
    try:
        got_device = _device_key(record.get("device"))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"设备字段无法解析: {record.get('device')!r}（{exc}）") from None
    if got_device != _device_key(expected_device):
        raise ValueError(
            f"设备不符: 记录 {record.get('device')!r} != 预期 "
            f"{expected_device!r}")


def _run_isolated(args: argparse.Namespace,
                  expected_platform: str | None = None,
                  ) -> tuple[list[dict], int]:
    modes = _parse_csv(args.modes, MODES, "modes")
    impls = _parse_csv(args.impls, IMPLS, "impls")
    if expected_platform is None:
        expected_platform = _expected_platform(args)
    expected_device = args.device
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
        child_record = None
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=args.case_timeout,
                env=os.environ.copy(), check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"child rc={proc.returncode}; stderr={proc.stderr[-500:]}")
            child_record = _extract_record(proc.stdout)
            _validate_record(child_record, case_name, shape, dtype, mode,
                             impl, expected_platform, expected_device)
            # P800 请求 triton: 实际命中必须为正整数（排除布尔）且
            # measured_impl == "triton"（#68 复审第 3 点: 缺字段/负数/null/
            # 零/正计数但 measured_impl="fallback" 均不得计入有效测量;
            # 异常记录保留计划身份+实测数据+原因, 命令非零退出）。
            # 判定按父进程请求的预期平台（复审 P2: 不以子进程自报为准）;
            # 其他无探针后端按各自能力处理（不强制命中字段）。
            if (impl == "triton"
                    and expected_platform == "p800-kunlunxin"):
                hits = child_record.get("triton_fwd_hits")
                if (not isinstance(hits, int) or isinstance(hits, bool)
                        or hits <= 0):
                    raise ValueError(
                        f"P800 请求 Triton 需要正整数实际命中, 记录 {hits!r}"
                        f"（measured_impl="
                        f"{child_record.get('measured_impl')!r}, "
                        f"fallback_reason="
                        f"{child_record.get('fallback_reason')!r}）")
                if child_record.get("measured_impl") != "triton":
                    raise ValueError(
                        "实测 impl 与请求不符: 记录 "
                        f"{child_record.get('measured_impl')!r} != 'triton'")
            record = child_record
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
            if child_record is not None:
                # 保留子进程实测数据（归档对照用）, 不计入有效测量
                record["measured"] = child_record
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

    expected_platform = _expected_platform(args)   # 父进程只解析一次
    records, failures = _run_isolated(args, expected_platform)
    result = {
        "schema": 2,
        "operator": "aten.gelu",
        "profile": expected_platform,
        "suite": args.suite,
        "isolated_subprocess_per_case": True,
        "method": f"warmup{args.warmup}+iters{args.iters}+synchronize",
        "modes": _parse_csv(args.modes, MODES, "modes"),
        "impls": _parse_csv(args.impls, IMPLS, "impls"),
        "records": records,
        "failures": failures,
    }
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                       encoding="utf-8")
        print(f"saved -> {out}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())