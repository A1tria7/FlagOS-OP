#!/usr/bin/env python3
"""Ascend 910 FlagGems efficient-attention 反向短序列 dq NaN 的固定配置对照（issue #86）。

只记录，不判定。只用 FlagGems 5.3.5 的函数直调，不经过候选包。autotune 的选型
是进程内状态，所以每个矩阵格点在独立子进程里把 ``_flash_attn_bwd_dq_fused``
固定到一个配置后再跑。输入固定为 B=2、H=4、D=16、非 causal。矩阵：

  A. BLOCK_M = 64 固定，S = 32 / 48（失败配置）与 S = 128（对照），fp16 / fp32
  B. BLOCK_M = 32 固定（限制异常调优配置），S = 16 / 17 / 32 / 48 / 63 / 128
  C. 不固定配置，S = 32 / 48 / 128 各 5 个独立进程，记录 autotune 选型与结果

每格记录：所选配置、dQ / dK / dV 的 NaN 个数、输出有限时对 CPU fp64 参考的最大
绝对误差。

用法: python3 probes/ascend910_efficient_attention_bwd_short_seq_probe.py
输出: probes/out/ascend910_efficient_attention_bwd_short_seq_probe_2026-12-18.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

OUT = (Path(__file__).resolve().parent / "out"
       / "ascend910_efficient_attention_bwd_short_seq_probe_2026-12-18.json")
B, H, D = 2, 4, 16
PIN_64 = "64,64,4,2"
PIN_32 = "32,64,4,2"
BEST = re.compile(r"best config selected:\s*BLOCK_M:\s*(\d+),\s*BLOCK_N:\s*(\d+),"
                  r"\s*num_warps:\s*(\d+)(?:,\s*num_ctas:\s*\d+)?,\s*num_stages:\s*(\d+)")

CHILD = r'''
import json, sys
import torch, torch_npu
import flag_gems.ops.flash_attention_backward  # noqa: F401  包属性被同名函数遮蔽, 模块从 sys.modules 取
from flag_gems.ops._scaled_dot_product_efficient_attention import _scaled_dot_product_efficient_attention as fwd
from flag_gems.ops.flash_attention_backward import scaled_dot_product_efficient_attention_backward as bwd
fb = sys.modules["flag_gems.ops.flash_attention_backward"]
seq, kind, pin = int(sys.argv[1]), sys.argv[2], sys.argv[3]
dtype = {"fp16": torch.float16, "fp32": torch.float32}[kind]
dev = "npu:0"
if pin != "unpinned":
    bm, bn, nw, ns = map(int, pin.split(","))
    kernel = fb._flash_attn_bwd_dq_fused
    kernel.configs = [c for c in kernel.configs
                      if (c.kwargs["BLOCK_M"], c.kwargs["BLOCK_N"], c.num_warps, c.num_stages) == (bm, bn, nw, ns)]
    assert len(kernel.configs) == 1, kernel.configs
g = torch.Generator().manual_seed(20261211)
q, k, v, go = [torch.randn(B_, H_, seq, D_, generator=g).to(dtype).to(dev) for _ in range(4)]
out, lse, seed, offset = fwd(q, k, v, None, True, 0.0, False, scale=None)
torch.npu.synchronize()
dq, dk, dv, _ = bwd(go, q, k, v, None, out, lse, seed, offset, 0.0, (True, True, True, False), is_causal=False, scale=None)
torch.npu.synchronize()
rec = {"seq": seq, "dtype": kind, "pinned": pin,
       "forward_finite": bool(torch.isfinite(out).all()) and bool(torch.isfinite(lse).all()),
       "nan": {"dq": int(torch.isnan(dq).sum()), "dk": int(torch.isnan(dk).sum()), "dv": int(torch.isnan(dv).sum())},
       "numel": int(dq.numel())}
if all(rec["nan"][n] == 0 for n in ("dq", "dk", "dv")):
    def leaf(t):
        return t.detach().float().cpu().double().requires_grad_(True)
    q64, k64, v64 = leaf(q), leaf(k), leaf(v)
    go64 = go.detach().float().cpu().double()
    s = torch.einsum("bhid,bhjd->bhij", q64, k64) * (q64.shape[-1] ** -0.5)
    o = torch.einsum("bhij,bhjd->bhid", torch.softmax(s, -1), v64)
    refs = torch.autograd.grad(o, (q64, k64, v64), go64)
    rec["max_abs_err_vs_cpu_fp64"] = {
        n: float((a.detach().float().cpu().double() - r).abs().max().item())
        for n, a, r in zip(("dq", "dk", "dv"), (dq, dk, dv), refs)}
print("PROBE_RESULT " + json.dumps(rec))
'''.replace("B_, H_", f"{B}, {H}").replace("D_", str(D))


def _child(seq, kind, pin):
    env = {**os.environ, "TRITON_PRINT_AUTOTUNING": "1"}
    proc = subprocess.run([sys.executable, "-c", CHILD, str(seq), kind, pin],
                          capture_output=True, text=True, timeout=900, env=env)
    record = None
    for line in proc.stdout.splitlines():
        if line.startswith("PROBE_RESULT "):
            record = json.loads(line[len("PROBE_RESULT "):])
    if record is None:
        tail = proc.stderr.strip().splitlines()
        record = {"seq": seq, "dtype": kind, "pinned": pin,
                  "child_returncode": proc.returncode,
                  "child_error": tail[-1][:200] if tail else ""}
    if pin == "unpinned":
        lines = proc.stdout.splitlines()
        for i, line in enumerate(lines):
            if "function _flash_attn_bwd_dq_fused" not in line:
                continue
            for follow in lines[i + 1:i + 6]:
                found = BEST.search(follow)
                if found:
                    record["autotune_selected"] = {
                        "BLOCK_M": int(found.group(1)), "BLOCK_N": int(found.group(2)),
                        "num_warps": int(found.group(3)), "num_stages": int(found.group(4))}
                    break
            break
    return record


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--repeat", type=int, default=5)
    args = ap.parse_args()
    matrix = []
    sections = (
        ("A: BLOCK_M=64 fixed (fail configs S=32/48, control S=128)", PIN_64,
         ("fp16", "fp32"), (32, 48, 128), 1),
        ("B: BLOCK_M=32 fixed (restricted tuning config)", PIN_32,
         ("fp16", "fp32"), (16, 17, 32, 48, 63, 128), 1),
        ("C: unpinned autotune", "unpinned", ("fp32",), (32, 48, 128), args.repeat),
    )
    for section, pin, kinds, seqs, repeat in sections:
        for kind in kinds:
            for seq in seqs:
                for run in range(1, repeat + 1):
                    record = _child(seq, kind, pin)
                    record.update(section=section)
                    if repeat > 1:
                        record["run"] = run
                    matrix.append(record)
                    print(section.split(":")[0], {k: v for k, v in record.items()
                                                   if k != "max_abs_err_vs_cpu_fp64"})
    payload = {
        "kind": "flaggems-efficient-attention-backward-short-seq-dq-nan",
        "issue": 86,
        "records_only_no_verdict": True,
        "scope": "FlagGems 5.3.5 function calls only "
                 "(_scaled_dot_product_efficient_attention + scaled_dot_product_efficient_attention_backward); "
                 "no candidate package involved",
        "shape": {"batch": B, "heads": H, "head_dim": D, "is_causal": False},
        "pin_target": "flag_gems.ops.flash_attention_backward._flash_attn_bwd_dq_fused.configs",
        "matrix": matrix,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("PROBE_JSON " + str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
