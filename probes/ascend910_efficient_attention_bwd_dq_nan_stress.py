#!/usr/bin/env python3
"""Ascend 910：同一芯片上有并发负载时，短序列反向 dQ/dK/dV NaN 是否出现（issue #86，诊断探针）。

只记录，不判定。复用 ``ascend910_efficient_attention_bwd_dq_nan_track.py`` 的子进程：
输入、调用路径、记录项与常规跟踪完全相同。差别只在被测子进程运行期间，同一芯片上
有一个并发负载进程，确认在跑之后再启动子进程，子进程返回后停掉它。

负载有两种：

  - ``matmul``：fp16 4096×4096 矩阵乘加 200 次小拷贝循环。12-23 的 stress 轮用的就是它。
  - ``alloc-churn``：反复“申请 1 GiB → 整块写一遍 → 计满后全部释放并归还驱动”。
    12-24 上午 run2 期间，另一租户的作业在 0 号芯片上把显存从 3 GiB 抬到 37 GiB 的
    约 90 秒里，连续三个被测进程全部出现异常（dK/dV 个别元素 NaN、dQ 整块没写），
    负载稳定后恢复正常。这一档是为了复现“并发内存分配压力”这个触发条件。

``--pairs N`` 时每个种子先跑一个带负载的子进程，紧接着跑一个不带负载的同种子子进程，
作为同一时间窗内的对照。

用法: python3 probes/ascend910_efficient_attention_bwd_dq_nan_stress.py --out <json> [--pairs N]
"""
from __future__ import annotations

import argparse
import datetime as _datetime
import importlib.util
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

TRACK = Path(__file__).with_name("ascend910_efficient_attention_bwd_dq_nan_track.py")
_spec = importlib.util.spec_from_file_location("dq_nan_track", TRACK)
track = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(track)

LOAD_MATMUL = r'''
import sys, time
import torch, torch_npu
duration = float(sys.argv[1])
dev = "npu:0"
torch.manual_seed(86)
a = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
b = torch.randn(4096, 4096, device=dev, dtype=torch.float16)
small = torch.randn(64, 64, device=dev)
target = torch.empty_like(small)
torch.npu.synchronize()
started = time.time()
iterations = 0
while time.time() - started < duration:
    a @ b
    for _ in range(200):
        target.copy_(small)
    torch.npu.synchronize()
    iterations += 1
    print("LOAD_BEAT", iterations, flush=True)
print("LOAD_DONE", iterations, flush=True)
'''

LOAD_ALLOC_CHURN = r'''
import sys, time
import torch, torch_npu
duration = float(sys.argv[1])
cap_blocks = int(float(sys.argv[2]))
dev = "npu:0"
torch.manual_seed(86)
held = []
beat = 0
oom = 0
started = time.time()
while time.time() - started < duration:
    try:
        block = torch.empty(268435456, device=dev, dtype=torch.float32)  # 1 GiB
        block.fill_(1.0)
        torch.npu.synchronize()
        held.append(block)
        beat += 1
        print("LOAD_BEAT", beat, len(held), flush=True)
        if len(held) >= cap_blocks:
            held.clear()
            torch.npu.empty_cache()
    except RuntimeError as exc:
        oom += 1
        held.clear()
        torch.npu.empty_cache()
        print("LOAD_OOM", beat, oom, str(exc)[-100:], flush=True)
        time.sleep(1.0)
print("LOAD_DONE", beat, oom, flush=True)
'''

LOAD_RAMP_HOLD = r"""
import sys, time
import torch, torch_npu
duration = float(sys.argv[1])
cap_blocks = int(float(sys.argv[2]))
dev = "npu:0"
torch.manual_seed(86)
src = torch.randn(33554432, dtype=torch.float32)          # 128 MiB, pinned
pin = src.pin_memory()
held = []
beat = 0
oom = 0
started = time.time()
while time.time() - started < duration:
    try:
        block = torch.empty(33554432, device=dev, dtype=torch.float32)  # 128 MiB
        block.copy_(pin, non_blocking=False)                 # H2D，模拟权重上传
        torch.npu.synchronize()
        held.append(block)
        beat += 1
        if beat % 4 == 0:
            print("LOAD_BEAT", beat, len(held), flush=True)
        if len(held) >= cap_blocks:
            held.clear()
            torch.npu.empty_cache()
            time.sleep(2.0)
    except RuntimeError as exc:
        oom += 1
        held.clear()
        torch.npu.empty_cache()
        print("LOAD_OOM", beat, oom, str(exc)[-100:], flush=True)
        time.sleep(1.0)
print("LOAD_DONE", beat, oom, flush=True)
"""

LOADS = {"matmul": LOAD_MATMUL, "alloc-churn": LOAD_ALLOC_CHURN, "ramp-hold": LOAD_RAMP_HOLD}


class Load:
    """并发负载进程。读线程持续回收它的 stdout，避免管道写满后负载停住。"""

    def __init__(self, code: str, argv: list[str]):
        self.beats = 0
        self.oom = 0
        self.done = None
        self.error = ""
        self._first = threading.Event()
        self.process = subprocess.Popen([sys.executable, "-c", code, *argv],
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            if line.startswith("LOAD_BEAT"):
                self.beats += 1
                self._first.set()
            elif line.startswith("LOAD_OOM"):
                self.oom += 1
            elif line.startswith("LOAD_DONE"):
                self.done = line.split()[1:]
        self._first.set()

    def _read_err(self):
        self.error = self.process.stderr.read()[-400:]

    def wait_running(self, timeout: float) -> bool:
        return self._first.wait(timeout)

    def stop(self):
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=60)
        time.sleep(0.5)
        return {"beats_total": self.beats, "oom_total": self.oom, "done": self.done,
                "returncode": self.process.returncode, "stderr_tail": self.error.strip().splitlines()[-1:]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--seqs", default="32")
    ap.add_argument("--dtypes", default="fp16,fp32")
    ap.add_argument("--load-seconds", type=float, default=300.0)
    ap.add_argument("--load-mode", choices=sorted(LOADS), default="alloc-churn")
    ap.add_argument("--alloc-cap-gib", type=float, default=4.0)
    ap.add_argument("--pairs", type=int, default=0,
                    help="每个种子在带负载子进程之后再跑一个不带负载的同种子子进程")
    ap.add_argument("--base-seed", type=int, default=track.BASE_SEED + 100)
    ap.add_argument("--round", default="stress")
    args = ap.parse_args()
    seqs = [int(x) for x in args.seqs.split(",")]
    dtypes = args.dtypes.split(",")
    started = _datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    runs: list[dict] = []
    out = Path(args.out)
    track.out_prefix = str(out)  # 子进程原始 stdout / stderr 落在 <out>.children/

    def run_child(seq, kind, seed, tag, loaded):
        record = track._child(seq, kind, seed)
        record["run"] = tag
        record["load_mode"] = args.load_mode if loaded else "none"
        record["load_confirmed"] = bool(loaded)
        return record

    def flush(finished: str | None = None) -> dict:
        summary = []
        for seq in seqs:
            for kind in dtypes:
                for mode in (args.load_mode, "none"):
                    group = [r for r in runs if r["seq"] == seq and r["dtype"] == kind and r["load_mode"] == mode]
                    if not group:
                        continue
                    summary.append({
                        "seq": seq, "dtype": kind, "load_mode": mode, "processes": len(group),
                        "first_call_abnormal": sum(1 for r in group if track._first_call_abnormal(r)),
                        "abnormal_any_step": sum(1 for r in group if track._any_abnormal(r)),
                        "load_beats_during_child": [r.get("load_beats_during_child") for r in group
                                                    if r.get("load_beats_during_child") is not None],
                        "aicore_pct_seen_before_child": [
                            (r["device_state_before"].get("npu0_chip0") or {}).get("aicore_pct") for r in group],
                        "hbm_used_mb_before_child": [
                            (r["device_state_before"].get("npu0_chip0") or {}).get("hbm_used_mb") for r in group],
                    })
        payload = {
            "kind": "flaggems-efficient-attention-backward-short-seq-dq-nan-stress",
            "issue": 86, "records_only_no_verdict": True, "round": args.round,
            "started_at": started, "finished_at": finished or "incomplete",
            "environment": {**track._environment(), "device_index_mapping": "npu:0 = NPU 0 chip 0"},
            "scope": "same child process and records as the tracking probe; a concurrent load process on the "
                     "same chip is confirmed running before each loaded child starts and stopped after it; "
                     "with --pairs an unloaded child with the same seed follows each loaded one",
            "load": {"mode": args.load_mode, "seconds_cap": args.load_seconds,
                     "alloc_cap_gib": args.alloc_cap_gib if args.load_mode in ("alloc-churn", "ramp-hold") else None,
                     "workload": LOADS[args.load_mode]},
            "shape": {"batch": track.B, "heads": track.H, "head_dim": track.D, "is_causal": False},
            "protocol": {"child": "see the tracking probe", "seeds": f"{args.base_seed} + run - 1",
                         "differs_from_tracking_rounds": "the concurrent load only"},
            "summary": summary, "runs": runs,
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        return payload

    for seq in seqs:
        for kind in dtypes:
            for run in range(1, args.repeat + 1):
                seed = args.base_seed + run - 1
                load = Load(LOADS[args.load_mode],
                            [str(args.load_seconds)] + ([str(args.alloc_cap_gib)]
                                                         if args.load_mode in ("alloc-churn", "ramp-hold") else []))
                confirmed = load.wait_running(180)
                beats0 = load.beats
                record, beats1, stop = None, None, {}
                try:
                    if confirmed:
                        record = run_child(seq, kind, seed, run, True)
                        beats1 = load.beats
                finally:
                    stop = load.stop()
                if record is None:
                    record = {"seq": seq, "dtype": kind, "seed": seed, "steps": {},
                              "child_returncode": None, "load_mode": args.load_mode, "load_confirmed": False,
                              "child_error": "load generator did not start: " + " ".join(stop.get("stderr_tail") or [])}
                    record["autotune_selected"] = {"_flash_attn_bwd_dq_fused": None, "_flash_attn_bwd_dkv": None}
                    record["wall_seconds"] = None
                    record["device_state_before"] = track._device_state()
                record["load_beats_before_child"] = beats0
                record["load_beats_during_child"] = None if beats1 is None else beats1 - beats0
                record["load_process"] = {k: v for k, v in stop.items() if k != "stderr_tail"}
                runs.append(record)
                print(f"S={seq} {kind} run={run} seed={seed} mode={record['load_mode']} "
                      f"first_call_abnormal={track._first_call_abnormal(record)} "
                      f"any_abnormal={track._any_abnormal(record)} rc={record['child_returncode']} "
                      f"{record['wall_seconds']}s beats={record['load_beats_during_child']} "
                      f"selected={record['autotune_selected']['_flash_attn_bwd_dq_fused']} "
                      f"hbm={(record['device_state_before'].get('npu0_chip0') or {}).get('hbm_used_mb')} "
                      f"aicore={(record['device_state_before'].get('npu0_chip0') or {}).get('aicore_pct')}"
                      + (f" CHILD_ERROR={record.get('child_error')!r}" if record.get("child_error") else ""), flush=True)
                if args.pairs:
                    pair = run_child(seq, kind, seed, run, False)
                    pair["load_beats_during_child"] = None
                    pair["load_process"] = {"skipped": True}
                    runs.append(pair)
                    print(f"S={seq} {kind} run={run} seed={seed} mode=none "
                          f"first_call_abnormal={track._first_call_abnormal(pair)} "
                          f"any_abnormal={track._any_abnormal(pair)} rc={pair['child_returncode']} "
                          f"{pair['wall_seconds']}s selected={pair['autotune_selected']['_flash_attn_bwd_dq_fused']}", flush=True)
                flush()
    payload = flush(_datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
    print("PROBE_JSON " + str(out))
    print(json.dumps(payload["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
