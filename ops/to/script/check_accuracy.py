#!/usr/bin/env python3
"""精度测试: 读 to 黄金 → 跑候选 → 判定（值 + 别名/新分配契约 + stride 契约）。"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parents[1]

IMPLS = {
    "reference": ("reference.py", "to_reference"),
    "torch": ("kernel/torch_level.py", "to_torch"),
    "triton": ("kernel/triton_level.py", "to_triton"),
}


def _load(path: str, entry: str):
    spec = importlib.util.spec_from_file_location(path.replace("/", "_")[:-3], HERE / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, entry)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--impl", default="reference", help="reference | torch | triton | <相对路径>:<入口函数>")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--golden", default=str(HERE / "goldendata"))
    args = ap.parse_args()
    if str(args.device).startswith("npu"):
        import torch_npu  # noqa: F401

    path, entry = args.impl.split(":") if ":" in args.impl else IMPLS[args.impl]
    fn = _load(path, entry)

    gspec = yaml.safe_load((HERE / "goldendata/inputs_spec.yaml").read_text())
    tol = gspec["tolerance"]
    idx = json.loads((Path(args.golden) / "index.json").read_text())

    n_pass = n_fail = 0
    worst = {"case": "", "dtype": "", "abs": 0.0}
    print(f"{'case':10s} {'src->dst':22s} {'layout':12s} {'alias':6s} {'abs_err':>10s} 判定")
    print("-" * 72)
    for f in idx["files"]:
        d = torch.load(Path(args.golden) / f["file"])
        base_dev = d["base"].to(args.device)
        inp = base_dev if d["layout"] == "contig" else base_dev.transpose(0, 1)
        tdt = getattr(torch, d["target_dtype"])
        mf = getattr(torch, d["memory_format"]) if d["memory_format"] else None
        copy_flag = bool(d["copy"])
        out = fn(inp, dtype=tdt, copy=copy_flag, memory_format=mf)
        exp = d["expected"]
        abs_err = float((out.float().cpu() - exp.float()).abs().max().item())
        if d["expect_alias"]:
            alias_ok = out is inp
        else:
            alias_ok = (out is not inp) and (out.data_ptr() != inp.data_ptr())
        stride_ok = list(out.stride()) == list(d["expected_stride"])
        dtype_ok = out.dtype == tdt
        ok = (abs_err <= tol["pointwise_abs"][d["target_dtype"]]) and alias_ok and stride_ok and dtype_ok
        n_pass, n_fail = n_pass + ok, n_fail + (not ok)
        if abs_err >= worst["abs"]:
            worst.update(case=d["case"], dtype=d["target_dtype"], abs=abs_err)
        pair_s = f"{d['dtype']}->{d['target_dtype']}"
        alias_tag = "self" if d["expect_alias"] else "new"
        print(
            f"{d['case']:10s} {pair_s:22s} {d['layout']:12s} {alias_tag:6s} {abs_err:>10.2e} {'✓' if ok else '✗'}"
            f"{'' if alias_ok else ' [别名契约不符]'}"
            f"{'' if stride_ok else ' [步长不符]'}"
        )
    print("-" * 72)
    print(f"结论: {n_pass} pass / {n_fail} fail · 最差 {worst['case']}({worst['dtype']}) abs={worst['abs']:.2e}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
