#!/usr/bin/env python3
"""Ascend 910 FlagGems efficient-attention 反向短序列 dQ NaN 的独立跟踪（issue #86）。

每个格点在新的子进程里用固定种子生成输入，不固定 autotune 配置。只用 FlagGems
5.3.5 的函数直调，不经过候选包。只记录，不判定。输入固定为 B=2、H=4、D=16、
非 causal。每个子进程记录：

  - autotune 为 ``_flash_attn_bwd_dq_fused`` 与 ``_flash_attn_bwd_dkv`` 实际选中的配置
  - dQ / dK / dV 的元素数、有限值数、NaN 数
  - 首个非有限值的扁平下标与 (b, h, s, d) 坐标
  - 三者各自对 CPU fp64 参考的最大绝对误差（该项全部有限时才给出）

矩阵：S = 32 / 48 / 64 / 128 × fp16 / fp32，每格 ``--repeat`` 个独立进程。

用法: python3 probes/ascend910_efficient_attention_bwd_short_seq_track.py
输出: probes/out/ascend910_efficient_attention_bwd_short_seq_track_2026-12-22.json
"""
from __future__ import annotations

import argparse
import datetime as _datetime
import json
import os
import re
import subprocess
import sys
from pathlib import Path

OUT = (Path(__file__).resolve().parent / "out"
       / "ascend910_efficient_attention_bwd_short_seq_track_2026-12-22.json")
B, H, D = 2, 4, 16
SEQS = (32, 48, 64, 128)
DTYPES = ("fp16", "fp32")
SEED = 20261211
BEST = re.compile(r"best config selected:\s*BLOCK_M:\s*(\d+),\s*BLOCK_N:\s*(\d+),"
                  r"\s*num_warps:\s*(\d+)(?:,\s*num_ctas:\s*\d+)?,\s*num_stages:\s*(\d+)")

CHILD = r'''
import json, sys
import torch, torch_npu
from flag_gems.ops._scaled_dot_product_efficient_attention import _scaled_dot_product_efficient_attention as fwd
from flag_gems.ops.flash_attention_backward import scaled_dot_product_efficient_attention_backward as bwd
seq, kind, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
dtype = {"fp16": torch.float16, "fp32": torch.float32}[kind]
dev = "npu:0"
g = torch.Generator().manual_seed(seed)
q, k, v, go = [torch.randn(B_, H_, seq, D_, generator=g).to(dtype).to(dev) for _ in range(4)]
out, lse, seed_, offset = fwd(q, k, v, None, True, 0.0, False, scale=None)
torch.npu.synchronize()
dq, dk, dv, _ = bwd(go, q, k, v, None, out, lse, seed_, offset, 0.0, (True, True, True, False), is_causal=False, scale=None)
torch.npu.synchronize()

def stat(t):
    finite = torch.isfinite(t)
    flat = (~finite).reshape(-1)
    rec = {"numel": t.numel(), "finite": int(finite.sum()), "nan": int(torch.isnan(t).sum()),
           "inf": int(torch.isinf(t).sum())}
    if not bool(finite.all()):
        idx = int(flat.nonzero()[0].item())
        b, h, sq, d = t.shape
        rec["first_nonfinite"] = {"flat_index": idx, "coords_bhsd": [idx // (h * sq * d), (idx // (sq * d)) % h, (idx // d) % sq, idx % d]}
    return rec

rec = {"seq": seq, "dtype": kind, "seed": seed,
       "forward_finite": bool(torch.isfinite(out).all()) and bool(torch.isfinite(lse).all()),
       "grads": {"dq": stat(dq), "dk": stat(dk), "dv": stat(dv)}}
def leaf(t):
    return t.detach().float().cpu().double().requires_grad_(True)
q64, k64, v64 = leaf(q), leaf(k), leaf(v)
go64 = go.detach().float().cpu().double()
s = torch.einsum("bhid,bhjd->bhij", q64, k64) * (q64.shape[-1] ** -0.5)
o = torch.einsum("bhij,bhjd->bhid", torch.softmax(s, -1), v64)
refs = torch.autograd.grad(o, (q64, k64, v64), go64)
rec["max_abs_err_vs_cpu_fp64"] = {
    n: (float((a.detach().float().cpu().double() - r).abs().max().item()) if rec["grads"][n]["finite"] == rec["grads"][n]["numel"] else None)
    for n, a, r in zip(("dq", "dk", "dv"), (dq, dk, dv), refs)}
print("PROBE_RESULT " + json.dumps(rec))
'''.replace("B_, H_", f"{B}, {H}").replace("D_", str(D))


def _selected(stdout, function):
    lines = stdout.splitlines()
    for i, line in enumerate(lines):
        if f"function {function}" not in line:
            continue
        for follow in lines[i + 1:i + 6]:
            found = BEST.search(follow)
            if found:
                return {"BLOCK_M": int(found.group(1)), "BLOCK_N": int(found.group(2)),
                        "num_warps": int(found.group(3)), "num_stages": int(found.group(4))}
        break
    return None


def _child(seq, kind, seed):
    env = {**os.environ, "TRITON_PRINT_AUTOTUNING": "1"}
    proc = subprocess.run([sys.executable, "-c", CHILD, str(seq), kind, str(seed)],
                          capture_output=True, text=True, timeout=900, env=env)
    record = None
    for line in proc.stdout.splitlines():
        if line.startswith("PROBE_RESULT "):
            record = json.loads(line[len("PROBE_RESULT "):])
    if record is None:
        tail = proc.stderr.strip().splitlines()
        record = {"seq": seq, "dtype": kind, "seed": seed, "child_returncode": proc.returncode,
                  "child_error": tail[-1][:200] if tail else ""}
    record["autotune_selected"] = {
        "_flash_attn_bwd_dq_fused": _selected(proc.stdout, "_flash_attn_bwd_dq_fused"),
        "_flash_attn_bwd_dkv": _selected(proc.stdout, "_flash_attn_bwd_dkv"),
    }
    return record


def _abnormal(record):
    grads = record.get("grads")
    if not grads:
        return True
    return any(grads[n]["finite"] != grads[n]["numel"] for n in ("dq", "dk", "dv"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--repeat", type=int, default=5)
    args = ap.parse_args()
    started = _datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    runs = []
    for seq in SEQS:
        for kind in DTYPES:
            for run in range(1, args.repeat + 1):
                record = _child(seq, kind, SEED)
                record["run"] = run
                runs.append(record)
                bad = _abnormal(record)
                print(f"S={seq} {kind} run={run} abnormal={bad} "
                      f"dq={record.get('grads', {}).get('dq', {})} "
                      f"selected={record['autotune_selected']}", flush=True)
    summary = []
    for seq in SEQS:
        for kind in DTYPES:
            group = [r for r in runs if r["seq"] == seq and r["dtype"] == kind]
            summary.append({
                "seq": seq, "dtype": kind, "processes": len(group),
                "abnormal_processes": sum(1 for r in group if _abnormal(r)),
                "dq_configurations_selected": sorted({json.dumps(r["autotune_selected"]["_flash_attn_bwd_dq_fused"], sort_keys=True) for r in group}),
                "max_abs_err_vs_cpu_fp64_when_finite": {
                    n: max((r["max_abs_err_vs_cpu_fp64"][n] for r in group if "max_abs_err_vs_cpu_fp64" in r), default=None)
                    for n in ("dq", "dk", "dv")},
            })
    payload = {
        "kind": "flaggems-efficient-attention-backward-short-seq-dq-nan-tracking",
        "issue": 86, "records_only_no_verdict": True,
        "started_at": started,
        "scope": "FlagGems 5.3.5 function calls only; no candidate package; new process per run; "
                 "fixed input seed; autotune not pinned",
        "shape": {"batch": B, "heads": H, "head_dim": D, "is_causal": False, "seed": SEED},
        "summary": summary, "runs": runs,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("PROBE_JSON " + str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
