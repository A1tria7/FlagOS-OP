#!/usr/bin/env python3
"""昇腾 910C：_efficient_attention_forward 小 head_dim 与大 head_dim 边界复验（issue #86，诊断探针）。

只记录，不判定。两种模式各跑一组 head_dim：

  - candidate：可丢弃 venv 里装了待测 wheel，`flag_gems.enable()` 全量启用后走
    ATen 入口 `torch.ops.aten._efficient_attention_forward`（候选的实现含 #91 的
    head_dim<16 零填充补齐）。
  - flaggems-direct：不装候选，直调 FlagGems 5.3.5 的函数
    `_scaled_dot_product_efficient_attention`（上游原样，无补齐）。

每个 (mode, head_dim) 一个新进程。形状 B=2、H=4、S=32、非 causal、无 bias、dropout=0。
记录命中（candidate 模式经 flagos_op.status() 的 efficient_attention 命中数）、输出
是否有限、异常类型与首行错误。

用法: python3 head_dim_boundary_probe.py --mode candidate|flaggems-direct --out <json>
"""
from __future__ import annotations

import argparse
import datetime as _datetime
import json
import subprocess
import sys
import time
from pathlib import Path

CHILD = r'''
import json, sys, time, traceback
import torch, torch_npu
mode = sys.argv[1]
hd = int(sys.argv[2])
dev = "npu:0"
rec = {"mode": mode, "head_dim": hd, "shape": {"B": 2, "H": 4, "S": 32}}
t0 = time.time()
try:
    if mode == "candidate":
        import flag_gems
        flag_gems.enable()
        import flagos_op
        q = torch.randn(2, 32, 4, hd, device=dev, dtype=torch.float16)   # BSHD
        k, v = q.clone(), q.clone()
        result = torch.ops.aten._efficient_attention_forward.default(
            q, k, v, None, None, None, None, None, 0., 0, True)
        torch.npu.synchronize()
        if len(result) != 6:
            raise RuntimeError(f"efficient_attention must return six outputs, got {len(result)}")
        out = result[0]
        rec["out_finite"] = bool(torch.isfinite(out).all())
        rec["num_outputs"] = len(result)
        st = flagos_op.status()["operators"].get("efficient_attention", {})
        rec["hits"] = st.get("hits", st)
    else:
        import flag_gems.ops._scaled_dot_product_efficient_attention as m
        fwd = sys.modules["flag_gems.ops._scaled_dot_product_efficient_attention"]._scaled_dot_product_efficient_attention
        q = torch.randn(2, 32, 4, hd, device=dev, dtype=torch.float16)   # FlagGems 函数按 (B, H, S, D)
        q = q.permute(0, 2, 1, 3).contiguous()
        k, v = q.clone(), q.clone()
        out, lse, seed, offset = fwd(q, k, v, None, True, 0.0, False, scale=None)
        torch.npu.synchronize()
        rec["out_finite"] = bool(torch.isfinite(out).all()) and bool(torch.isfinite(lse).all())
    rec["ok"] = True
except Exception as exc:
    rec["ok"] = False
    rec["error_type"] = type(exc).__name__
    rec["error_first_line"] = str(exc).splitlines()[0][:200] if str(exc) else ""
    rec["trace_tail"] = traceback.format_exc().strip().splitlines()[-1][:200]
rec["seconds"] = round(time.time() - t0, 2)
print("PROBE_RESULT " + json.dumps(rec))
'''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("candidate", "flaggems-direct"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--head-dims", default="4,8,16,128,192,256")
    ap.add_argument("--python", default=sys.executable, help="candidate 模式传可丢弃 venv 的解释器")
    args = ap.parse_args()
    head_dims = [int(x) for x in args.head_dims.split(",")]
    started = _datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    runs = []
    for hd in head_dims:
        env = {**__import__("os").environ, "TRITON_PRINT_AUTOTUNING": "0"}
        proc = subprocess.run([args.python, "-c", CHILD, args.mode, str(hd)],
                              capture_output=True, text=True, timeout=600, env=env)
        rec = None
        for line in proc.stdout.splitlines():
            if line.startswith("PROBE_RESULT "):
                rec = json.loads(line[len("PROBE_RESULT "):])
        if rec is None:
            tail = proc.stderr.strip().splitlines()
            rec = {"mode": args.mode, "head_dim": hd, "ok": False,
                   "child_returncode": proc.returncode,
                   "error_first_line": tail[-1][:200] if tail else ""}
        rec["child_returncode"] = proc.returncode
        runs.append(rec)
        print(json.dumps(rec, ensure_ascii=False)[:300], flush=True)
    payload = {
        "kind": "ascend910-efficient-attention-head-dim-boundary-probe",
        "issue": 86, "records_only_no_verdict": True,
        "started_at": started,
        "finished_at": _datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": args.mode, "head_dims": head_dims,
        "runs": runs,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("PROBE_JSON " + args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
