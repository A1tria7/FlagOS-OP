#!/usr/bin/env python3
"""Gowalla replica 三份归档的脚本化判定（评审 2026-12-01 第 1 点）。

读取 baseline / injected-分块 / injected-不分块 三份 JSON, 逐项检查:

  1) 同配置: nodes / dim / density / nnz / steps 三份一致;
  2) loss 轨迹: 全部有限且三份**逐值一致**（同图同种子的位级可复现口径;
     任一非有限值或跨进程不一致 → 非零退出）;
  3) injected 实测交付命中 == steps × 2（每步两层传播, 每步两次 SpMM）;
     缺失或不足 → 非零退出;
  4) 命中口径分列: baseline 的 total_spmm_calls 为按步数推算的**逻辑
     调用数**（其 baseline 实现为显式 index_add, 不经注册——实际交付
     命中为 0/不适用）; injected 的 total_spmm_calls 为注册入口实测
     counter。两类数字在输出中分列, 不混用。

用法:
  gowalla_compare.py --base <base.json> \
      --inj-chunked <inj_chunked.json> --inj-full <inj_full.json> \
      [--max-loss-abs 0.0]

退出码: 0 = 全部检查通过; 1 = 任一失败。
复用说明: 输出/梯度位级断言的等价检查已由 ops/spmm/test/framework_level.py
的 framework 层承担（两进程输出/梯度逐位对拍）; 本脚本聚焦训练步归档的
可判定化。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def _load(path: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("nodes", "dim", "density", "nnz", "steps", "losses",
                "total_spmm_calls", "mode"):
        if key not in data:
            raise SystemExit(f"{path}: 缺少字段 {key!r}")
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="baseline JSON（index_add 回退）")
    ap.add_argument("--inj-chunked", required=True, help="injected 分块 JSON")
    ap.add_argument("--inj-full", required=True, help="injected 不分块 JSON")
    ap.add_argument("--expect-injected-calls", type=int, default=None,
                    help="injected 交付命中期望值（缺省 = steps × 2）")
    args = ap.parse_args()

    runs = {
        "base": _load(args.base),
        "inj_chunked": _load(args.inj_chunked),
        "inj_full": _load(args.inj_full),
    }
    errs: list[str] = []
    info: list[str] = []

    # 1) 同配置
    keys = ("nodes", "dim", "density", "nnz", "steps")
    ref = runs["base"]
    for tag, run in runs.items():
        diff = [k for k in keys if run[k] != ref[k]]
        if diff:
            errs.append(f"{tag}: 配置不一致 {diff}")
    steps = ref["steps"]
    expect_calls = (args.expect_injected_calls if
                    args.expect_injected_calls is not None else steps * 2)

    # 2) loss 轨迹: 有限 + 三份逐值一致
    for tag, run in runs.items():
        losses = run["losses"]
        if len(losses) != steps:
            errs.append(f"{tag}: loss 步数 {len(losses)} != {steps}")
        if not all(math.isfinite(x) for x in losses):
            errs.append(f"{tag}: loss 含非有限值")
    same = (runs["base"]["losses"] == runs["inj_chunked"]["losses"]
            == runs["inj_full"]["losses"])
    if not same:
        errs.append("loss 轨迹跨进程不一致（要求逐值一致）")
    else:
        info.append("loss 轨迹: 三份逐值一致 ✓")

    # 3) injected 实测交付命中（counter 实测值）
    for tag in ("inj_chunked", "inj_full"):
        got = runs[tag]["total_spmm_calls"]
        if got != expect_calls:
            errs.append(f"{tag}: 注入交付命中 {got} != 期望 {expect_calls}")
        else:
            info.append(f"{tag}: 注入实测交付命中 {got} ✓")

    # 4) baseline 口径分列（逻辑推算, 非实测交付命中）
    got = runs["base"]["total_spmm_calls"]
    if got != steps * 2:
        info.append(f"base: 逻辑调用数 {got} != steps×2={steps * 2}（提示性, 不判失败）")
    info.append("base: total_spmm_calls 为按步数推算的逻辑调用数"
                "（baseline 实现为显式 index_add, 实际交付命中 0/不适用）"
                "——与 injected 的实测 counter 分列")

    # 5) 分块计数（提示性对照）
    for tag in ("inj_chunked", "inj_full"):
        ce, ck = runs[tag].get("chunk_elems"), runs[tag].get("chunks")
        info.append(f"{tag}: chunk_elems={ce}, chunks={ck}")

    for line in info:
        print(" -", line)
    for line in errs:
        print("FAIL:", line)
    print(f" Gowalla replica 判定: {'PASS' if not errs else 'FAIL'}"
          f"（{len(errs)} 项失败）")
    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
