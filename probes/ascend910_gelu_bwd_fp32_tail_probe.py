#!/usr/bin/env python3
"""Ascend 910 gelu 反向 fp32 tanh 尾部误差诊断（issue #86 / PR #93）。

只记录，不判定。三部分：
  1. 回放 ``ops/gelu/test/kernel_level.py`` 反向对拍的六组固定输入，按用例的
     原阈值（fp32 1e-5、半精度 1e-2）报告最大绝对误差。
  2. 保留超过 1e-5 的可复现样例：按同一生成规则从种子 0 起确定性扫描，记录
     头两个超限种子的最大误差点（下标、x、kernel 值、参考值、绝对与相对误差）。
  3. 评估逐元素“绝对 + 相对”判据：max_i err_i / (atol + rtol * |ref_i|)。

用法: python3 probes/ascend910_gelu_bwd_fp32_tail_probe.py
输出: probes/out/ascend910_gelu_bwd_fp32_tail_probe_2026-12-18.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OP_DIR = ROOT / "ops" / "gelu"
for p in (str(OP_DIR), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

OUT = (Path(__file__).resolve().parent / "out"
       / "ascend910_gelu_bwd_fp32_tail_probe_2026-12-18.json")
DEVICE = "npu:0"
SHAPE = (64, 3072)
TEST_TOL = {"torch.float32": 1e-5, "torch.float16": 1e-2, "torch.bfloat16": 1e-2}
DTYPES = ("torch.float32", "torch.float16", "torch.bfloat16")
MODES = ("none", "tanh")
CRITERIA = ((1e-5, 5e-6), (1e-5, 1e-5), (1e-5, 2e-5))


def _inputs(seed, dtype, torch):
    gen = torch.Generator().manual_seed(seed)
    x = (torch.randn(*SHAPE, generator=gen) * 2).to(dtype).to(DEVICE)
    g = torch.randn(*SHAPE, generator=gen).to(dtype).to(DEVICE)
    return x, g


def _truth_cpu_fp64(x, g, mode, torch):
    """CPU float64 真值（输入先转 fp32 再转 fp64，与设备侧输入逐位相同）。"""
    x64 = x.detach().float().cpu().double()
    g64 = g.detach().float().cpu().double()
    if mode == "none":
        d = (0.5 * (1.0 + torch.erf(x64 / math.sqrt(2.0)))
             + x64 * torch.exp(-0.5 * x64 * x64) / math.sqrt(2.0 * math.pi))
    else:
        k = math.sqrt(2.0 / math.pi)
        t = torch.tanh(k * (x64 + 0.044715 * x64 * x64 * x64))
        d = 0.5 * (1.0 + t) + 0.5 * x64 * (1.0 - t * t) * k * (1.0 + 3.0 * 0.044715 * x64 * x64)
    return g64 * d


def _evaluate(x, g, mode, torch, backward, reference):
    dx = backward(g, x, mode).float()
    ref = reference(g, x, mode).float()
    err = (dx - ref).abs()
    flat = int(err.argmax().item())
    kernel_v = dx.flatten()[flat].item()
    ref_v = ref.flatten()[flat].item()
    abs_e = err.flatten()[flat].item()
    truth = _truth_cpu_fp64(x, g, mode, torch)
    truth_v = float(truth.flatten()[flat].item())
    ratio = {}
    for atol, rtol in CRITERIA:
        bound = atol + rtol * ref.abs()
        ratio[f"atol={atol:g},rtol={rtol:g}"] = float((err / bound).max().item())
    return {
        "max_abs_err": float(err.max().item()),
        "over_1e-5_elements": int((err > 1e-5).sum().item()),
        "max_rel_err_over_all": float((err / ref.abs().clamp_min(1e-30)).max().item()),
        "at_max": {
            "index": flat,
            "x": float(x.flatten()[flat].item()),
            "kernel": kernel_v,
            "reference": ref_v,
            "abs_err": abs_e,
            "rel_err": abs_e / abs(ref_v) if ref_v else None,
            "cpu_fp64_truth": truth_v,
            "kernel_minus_truth": kernel_v - truth_v,
            "reference_minus_truth": ref_v - truth_v,
        },
        "max_abs_ref": float(ref.abs().max().item()),
        "kernel_vs_cpu_fp64": {
            "max_abs_err": float((dx.cpu().double() - truth).abs().max().item()),
            "max_rel_err": float(((dx.cpu().double() - truth).abs() / truth.abs().clamp_min(1e-30)).max().item()),
        },
        "reference_vs_cpu_fp64": {
            "max_abs_err": float((ref.cpu().double() - truth).abs().max().item()),
            "max_rel_err": float(((ref.cpu().double() - truth).abs() / truth.abs().clamp_min(1e-30)).max().item()),
        },
        "elementwise_abs_plus_rel_max_ratio": ratio,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--scan-seeds", type=int, default=64)
    ap.add_argument("--want-over", type=int, default=2)
    args = ap.parse_args()

    import torch
    import torch_npu  # noqa: F401
    from importlib import metadata

    from kernel import platform as _platform
    from reference import gelu_backward_reference

    backward = _platform.get_backend("ascend910").gelu_backward_triton
    torch.npu.synchronize()

    replay = []
    for i, mode in enumerate(MODES):
        for j, name in enumerate(DTYPES):
            dtype = getattr(torch, name.split(".")[1])
            x, g = _inputs(20261217 + 10 * i + j, dtype, torch)
            r = _evaluate(x, g, mode, torch, backward, gelu_backward_reference)
            r.update(mode=mode, dtype=name, seed=20261217 + 10 * i + j,
                     test_tol=TEST_TOL[name],
                     within_test_tol=r["max_abs_err"] < TEST_TOL[name])
            replay.append(r)
            print(f"replay {mode:4s} {name:14s} max_abs_err={r['max_abs_err']:.3e} "
                  f"tol={TEST_TOL[name]:g} within={r['within_test_tol']}")

    over, scanned, worst = [], 0, 0.0
    for seed in range(args.scan_seeds):
        x, g = _inputs(seed, torch.float32, torch)
        r = _evaluate(x, g, "tanh", torch, backward, gelu_backward_reference)
        scanned += 1
        worst = max(worst, r["max_abs_err"])
        if r["max_abs_err"] >= 1e-5:
            r.update(mode="tanh", dtype="torch.float32", seed=seed)
            over.append(r)
            print(f"over-limit seed={seed} max_abs_err={r['max_abs_err']:.3e} "
                  f"x={r['at_max']['x']:.3f} ref={r['at_max']['reference']:.4f} "
                  f"rel={r['at_max']['rel_err']:.2e}")
            if len(over) >= args.want_over:
                break

    payload = {
        "kind": "gelu-backward-fp32-tanh-tail-diagnostic",
        "issue": 86,
        "records_only_no_verdict": True,
        "device_double_note": "torch_npu 在本机对 double 算子告警并按 float 计算（ToKernelNpu.cpp），设备侧参考因此不是真正的 fp64；另附 CPU fp64 真值对照",
        "environment": {
            "device": DEVICE,
            "model": str(torch.npu.get_device_name(0)),
            "torch": str(torch.__version__),
            "flag_gems": metadata.version("flag_gems"),
        },
        "input_rule": "gen=Generator().manual_seed(seed); x=(randn(64,3072,gen)*2).to(dtype).to(npu); g=randn(64,3072,gen).to(dtype).to(npu)",
        "shape": list(SHAPE),
        "test_seed_rule": "20261217 + 10*mode_index + dtype_index",
        "test_replay": replay,
        "over_limit_scan": {
            "criterion": "tanh fp32 max_abs_err >= 1e-5",
            "seeds_scanned": scanned,
            "worst_max_abs_err": worst,
            "samples": over,
        },
        "criteria_evaluated": [f"atol={a:g},rtol={r:g}" for a, r in CRITERIA],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("PROBE_JSON " + str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
