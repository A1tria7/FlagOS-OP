#!/usr/bin/env python3
"""efficient_attention 黄金精度校验（ascend910）。

用法: python3 script/check_accuracy.py --device npu:0
"""
from __future__ import annotations

import argparse
import json
import math as _math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="npu:0")
    args = ap.parse_args()
    from kernel.ascend910 import efficient_attention_forward as eaf

    dev = torch.device(args.device)
    if dev.type == "npu":
        torch.npu.set_device(dev)
    index = json.loads((HERE / "goldendata" / "data" / "index.json")
                       .read_text())
    passed = failed = 0
    worst_out = worst_grad = 0.0
    for entry in index["files"]:
        payload = torch.load(HERE / "goldendata" / "data" / entry["file"],
                             weights_only=False)
        q = payload["q"].to(dev)
        k = payload["k"].to(dev)
        v = payload["v"].to(dev)
        causal = payload["causal"]
        r = eaf(q, k, v, None, None, None, None, None, 0.0,
                1 if causal else 0, True)
        out, lse = r[0], r[1]
        def _rel(got, ref):
            r = ref.float().abs().max().clamp_min(1e-30)
            return ((got.float() - ref.float()).abs().max() / r).item()

        e_out = _rel(out, payload["expected_out"].to(dev).float())
        # LSE 值随输入幅值增长（large_values 下数百），绝对误差不可比
        # → 统一相对误差（复审 #81 二轮第 4 点）
        e_lse = _rel(lse.float(), payload["expected_lse"].to(dev).float())
        qg, kg, vg = (t.detach().clone().requires_grad_(True)
                      for t in (q, k, v))
        rg = eaf(qg, kg, vg, None, None, None, None, None, 0.0,
                 1 if causal else 0, True)
        # fp64 参考梯度按 grad_outputs=ones 求得（gen_golden 口径）
        go = torch.ones_like(rg[0])
        dgq, dgk, dgv = torch.autograd.grad(rg[0], (qg, kg, vg), go)
        # 梯度同样相对误差（GEMM 档口径）；dq/dk/dv **各自**先判
        # 有限且在阈值内，再取最大用于展示——Python max 会忽略排在
        # 有限值后面的 NaN（复审 #83 第 1 点：dk/dv 全 NaN 漏报）
        grad_rel = {
            "dq": _rel(dgq, payload["expected_dq"].to(dev).float()),
            "dk": _rel(dgk, payload["expected_dk"].to(dev).float()),
            "dv": _rel(dgv, payload["expected_dv"].to(dev).float()),
        }
        tol_pw = 1e-5 if entry["dtype"] == "float32" else 1e-2
        tol_gemm = 1e-5 if entry["dtype"] == "float32" else 5e-2
        grad_failures = [f"{k}_rel={v}" for k, v in grad_rel.items()
                         if not _math.isfinite(v) or v >= tol_gemm]
        e_grad = max(grad_rel.values())
        # output/LSE: pointwise 档（fp32 1e-5 / 半精度 1e-2）;
        # 梯度: GEMM/乘加放大档（fp32 1e-5 / 半精度 5e-2）——
        # docs/acceptance.md 容差权威表（复审 #81 二轮第 4 点）
        ok = (e_out < tol_pw and e_lse < tol_pw and not grad_failures)
        passed, failed = passed + ok, failed + (not ok)
        worst_out = max(worst_out, e_out)
        worst_grad = max(worst_grad, e_grad)
        if not ok:
            print(f"FAIL {entry['file']} out={e_out} lse={e_lse} "
                  f"grad={e_grad}"
                  + (f" grad_failures={grad_failures}"
                     if grad_failures else ""))
    total = passed + failed
    print(f"[efficient_attention@{dev}] {passed}/{total} PASS, "
          f"worst_out_rel={worst_out:.3e}, worst_grad_rel={worst_grad:.3e}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
