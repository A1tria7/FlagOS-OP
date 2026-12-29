#!/usr/bin/env python3
"""Ascend 910 FlagGems efficient-attention 反向短序列 dQ NaN 跟踪（第二轮起，issue #86）。

只记录，不判定。只用 FlagGems 5.3.5 的函数直调，不经过候选包。输入固定为
B=2、H=4、D=16、非 causal。矩阵是 S = 32 / 48 / 64 / 128 × fp16 / fp32，每格
``--repeat`` 个独立进程；进程 i 的输入种子是 ``--base-seed`` + i - 1，逐个记录。

与第一轮（#94 的 ``ascend910_efficient_attention_bwd_short_seq_track.py``）相同的部分：
第一次调用走公开函数 ``scaled_dot_product_efficient_attention_backward``，不固定
autotune 配置，从子进程 stdout 解析 ``_flash_attn_bwd_dq_fused`` 与
``_flash_attn_bwd_dkv`` 实际选中的配置。

本轮新增的记录项（都在第一次调用之后做，不改变第一次调用的条件）：

  1. 同进程重复调用。第一次调用之后再调两次公开函数，中间那次之前先释放缓存块并
     用哨兵值（1e4）预填一块设备内存。输出里等于哨兵值的元素只可能来自没被 kernel
     写到的位置，用来区分“算出了 NaN”和“输出根本没写”。
  2. 同进程逐配置直调 ``_flash_attn_bwd_dq_fused``。10 个候选配置各固定一次，输出
     dQ 与 D 都先用哨兵值填满，记录 NaN 个数、未写个数和对 CPU fp64 参考的最大误差。
  3. 每个进程启动前的设备状态：NPU 0 的功耗、温度、各芯片 AICore 占用、0 号芯片上的
     进程数，以及主机负载。

用法: python3 probes/ascend910_efficient_attention_bwd_dq_nan_track.py --out <json> [--repeat 10]
"""
from __future__ import annotations

import argparse
import datetime as _datetime
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

B, H, D = 2, 4, 16
SEQS = (32, 48, 64, 128)
DTYPES = ("fp16", "fp32")
BASE_SEED = 20261211
BEST = re.compile(r"best config selected:\s*BLOCK_M:\s*(\d+),\s*BLOCK_N:\s*(\d+),"
                  r"\s*num_warps:\s*(\d+)(?:,\s*num_ctas:\s*\d+)?,\s*num_stages:\s*(\d+)")
NPU_ROW = re.compile(r"^\|\s*(\d+)\s+(\S+)\s*\|\s*(\S+)\s*\|"
                     r"\s*([\d.-]+)\s+([\d.-]+)\s+[\d.-]+\s*/\s*[\d.-]+\s*\|")
CHIP_ROW = re.compile(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*([0-9A-Fa-f:.]+)\s*\|"
                      r"\s*([\d.-]+)\s+[\d.-]+\s*/\s*[\d.-]+\s+([\d.-]+)\s*/\s*([\d.-]+)\s*\|")

CHILD = r'''
import json, math, sys, time, traceback


def _crash(exc_type, exc, tb):
    # 步骤之外的异常（导入、输入生成、前向）也要落到 stdout，父进程才能记录
    print("PROBE_CRASH " + json.dumps({"error": "".join(traceback.format_exception(exc_type, exc, tb))[-1500:]}))
    sys.__excepthook__(exc_type, exc, tb)


sys.excepthook = _crash
B_, H_, D_ = __SHAPE__
import torch, torch_npu
import triton
import flag_gems.ops.flash_attention_backward  # noqa: F401  包属性被同名函数遮蔽, 模块从 sys.modules 取
from flag_gems.ops._scaled_dot_product_efficient_attention import _scaled_dot_product_efficient_attention as fwd
fb = sys.modules["flag_gems.ops.flash_attention_backward"]
bwd = fb.scaled_dot_product_efficient_attention_backward
seq, kind, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
dtype = {"fp16": torch.float16, "fp32": torch.float32}[kind]
dev = "npu:0"
SENT = 1e4
t0 = time.time()
g = torch.Generator().manual_seed(seed)
q, k, v, go = [torch.randn(B_, H_, seq, D_, generator=g).to(dtype).to(dev) for _ in range(4)]
out, lse, pseed, poff = fwd(q, k, v, None, True, 0.0, False, scale=None)
torch.npu.synchronize()
rec = {"seq": seq, "dtype": kind, "seed": seed, "pid": __import__("os").getpid(),
       "forward_finite": bool(torch.isfinite(out).all()) and bool(torch.isfinite(lse).all()),
       "steps": {}}
try:
    def leaf(t):
        return t.detach().float().cpu().double().requires_grad_(True)
    q64, k64, v64 = leaf(q), leaf(k), leaf(v)
    go64 = go.detach().float().cpu().double()
    s = torch.einsum("bhid,bhjd->bhij", q64, k64) * (D_ ** -0.5)
    o = torch.einsum("bhij,bhjd->bhid", torch.softmax(s, -1), v64)
    refs = torch.autograd.grad(o, (q64, k64, v64), go64)
    d_ref = (out.detach().float().cpu().double() * go64).sum(-1)   # (B, H, S)
    rec["steps"]["reference"] = "ok"
except Exception:
    rec["steps"]["reference"] = traceback.format_exc()[-400:]

def stat(t, layout="bhsd"):
    finite = torch.isfinite(t)
    r = {"numel": t.numel(), "finite": int(finite.sum()), "nan": int(torch.isnan(t).sum()),
         "inf": int(torch.isinf(t).sum())}
    bad = (~finite).reshape(-1).nonzero().flatten().tolist()
    d1, d2, d3, d4 = t.shape
    if layout == "bhsd":              # 公开函数返回 (B, H, S, D)，一个 (b, h) 块在内存里连续
        Hq, Sq, Dq = d2, d3, d4

        def coords_of(i):
            return [i // (Hq * Sq * Dq), (i // (Sq * Dq)) % Hq, (i // Dq) % Sq, i % Dq]

        def block_of(i):
            return i // (Sq * Dq)
    else:                              # 直调启动 (B, S, H, D)，一个 (b, h) 块在内存里跨步
        Sq, Hq, Dq = d2, d3, d4

        def coords_of(i):
            return [i // (Sq * Hq * Dq), (i // (Hq * Dq)) % Sq, (i // Dq) % Hq, i % Dq]

        def block_of(i):
            return (i // (Sq * Hq * Dq)) * Hq + (i % (Hq * Dq)) // Dq

    if bad:
        r["first_nonfinite_bhsd"] = coords_of(bad[0])
        r["nonfinite_coords"] = [coords_of(i) for i in bad[:64]]
        if len(bad) > 64:
            r["nonfinite_coords_capped_at"] = 64
        r["nonfinite_block_ids"] = sorted({block_of(i) for i in bad})
    return r


def public(tag):
    t = time.time()
    dq, dk, dv, _ = bwd(go, q, k, v, None, out, lse, pseed, poff, 0.0, (True, True, True, False), is_causal=False, scale=None)
    torch.npu.synchronize()
    r = {"seconds": round(time.time() - t, 3),
         "grads": {n: stat(x) for n, x in (("dq", dq), ("dk", dk), ("dv", dv))}}
    r["max_abs_err_vs_cpu_fp64"] = {
        n: (float((x.detach().float().cpu().double() - ref).abs().max().item())
            if all(r["grads"][m]["finite"] == r["grads"][m]["numel"] for m in ("dq", "dk", "dv")) else None)
        for n, x, ref in zip(("dq", "dk", "dv"), (dq, dk, dv), refs)}
    return r, dq

try:
    rec["steps"]["call1"], _ = public("call1")            # 与第一轮同条件：不固定配置，不预填
except Exception:
    rec["steps"]["call1"] = {"error": traceback.format_exc()[-600:]}

try:
    torch.npu.empty_cache()
    pad = torch.full((4 * 1024 * 1024,), SENT, dtype=dtype, device=dev)
    torch.npu.synchronize()
    del pad
    r, dq2 = public("call2")
    r["dq_elements_equal_sentinel"] = int((dq2 == SENT).sum())
    rec["steps"]["call2_prefilled"] = r
except Exception:
    rec["steps"]["call2_prefilled"] = {"error": traceback.format_exc()[-600:]}

try:
    rec["steps"]["call3"], _ = public("call3")
except Exception:
    rec["steps"]["call3"] = {"error": traceback.format_exc()[-600:]}

try:
    qb, kb, vb, gob, ob = [t.permute(0, 2, 1, 3).contiguous() for t in (q, k, v, go, out)]
    kern = fb._flash_attn_bwd_dq_fused
    original = list(kern.configs)
    scale = D_ ** -0.5
    inf = 2 * seq + 1
    sweep = []
    for cfg in original:
        bm, bn = cfg.kwargs["BLOCK_M"], cfg.kwargs["BLOCK_N"]
        kern.configs = [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=cfg.num_warps, num_stages=cfg.num_stages)]
        kern.cache.clear()
        dQ = torch.full((B_, seq, H_, D_), SENT, dtype=dtype, device=dev)
        Db = torch.full((B_, H_, seq), SENT, dtype=torch.float32, device=dev)
        item = {"config": [bm, bn, cfg.num_warps, cfg.num_stages]}
        try:
            kern[(triton.cdiv(seq, bm), B_, H_)](
                qb, kb, vb, gob, ob, lse, Db, dQ, qb, qb, qb,
                scale, 1, inf, inf, 0.0, 1.0, 0, 0, 0, 0, 0,
                qb.stride(0), qb.stride(1), qb.stride(2), qb.stride(3),
                kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                ob.stride(0), ob.stride(1), ob.stride(2), ob.stride(3),
                lse.stride(0), lse.stride(1), Db.stride(0), Db.stride(1),
                0, 0, 0, 0, seq, seq,
                HEAD_DIM=D_, IS_CAUSAL=False, IS_DROPOUT=False, HAS_WINDOW=False,
                HAS_ALIBI=False, HAS_BIAS=False, DO_BIAS_GRAD=False)
            torch.npu.synchronize()
            item["dq_nan"] = int(torch.isnan(dQ).sum())
            item["dq_inf"] = int(torch.isinf(dQ).sum())
            unwritten = (dQ == SENT).reshape(-1).nonzero().flatten().tolist()
            item["dq_unwritten_sentinel"] = len(unwritten)
            if unwritten:
                b_, h_, sq_, d_ = dQ.shape          # (B, S, H, D)
                item["dq_unwritten_flat_first"] = unwritten[0]
                item["dq_unwritten_flat_last"] = unwritten[-1]
                item["dq_unwritten_flat_sample"] = unwritten[:32]
                item["dq_unwritten_block_ids"] = sorted({(i // (sq_ * h_ * d_)) * h_
                                                         + (i % (h_ * d_)) // d_
                                                         for i in unwritten})
                item["dq_unwritten_contiguous"] = len(unwritten) == unwritten[-1] - unwritten[0] + 1
            item["D_nan"] = int(torch.isnan(Db).sum())
            item["D_unwritten_sentinel"] = int((Db == SENT).sum())
            if item["dq_nan"] == 0 and item["dq_inf"] == 0:
                item["dq_max_abs_err_vs_cpu_fp64"] = float((dQ.permute(0, 2, 1, 3).float().cpu().double() - refs[0]).abs().max().item())
            if item["D_nan"] == 0:
                item["D_max_abs_err_vs_cpu_fp64"] = float((Db.float().cpu().double() - d_ref).abs().max().item())
        except Exception:
            item["error"] = traceback.format_exc()[-400:]
        sweep.append(item)
    kern.configs = original
    rec["steps"]["sweep_pinned_dq_configs"] = sweep
except Exception:
    rec["steps"]["sweep_pinned_dq_configs"] = {"error": traceback.format_exc()[-600:]}
rec["seconds_total"] = round(time.time() - t0, 3)
print("PROBE_RESULT " + json.dumps(rec))
'''.replace("__SHAPE__", f"{B}, {H}, {D}")


def _selected(stdout: str, function: str):
    lines = stdout.splitlines()
    for i, line in enumerate(lines):
        if f"function {function}" not in line:
            continue
        for follow in lines[i + 1:i + 6]:
            found = BEST.search(follow)
            if found:
                return [int(found.group(1)), int(found.group(2)), int(found.group(3)), int(found.group(4))]
        break
    return None


def _device_state() -> dict:
    state = {"at": _datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
             "host_loadavg": [round(x, 2) for x in os.getloadavg()]}
    try:
        text = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=60).stdout
        chips, current = [], None
        for line in text.splitlines():
            npu = NPU_ROW.match(line)
            if npu:
                current = {"npu": int(npu.group(1)), "name": npu.group(2), "health": npu.group(3),
                           "power_w": npu.group(4), "temp_c": npu.group(5)}
                continue
            chip = CHIP_ROW.match(line)
            if chip and current is not None:
                chips.append({**current, "chip": int(chip.group(1)), "aicore_pct": chip.group(4),
                              "hbm_used_mb": chip.group(5), "hbm_total_mb": chip.group(6)})
                current = None
        state["npu0_chip0"] = next((c for c in chips if c["npu"] == 0 and c["chip"] == 0), None)
        state["chips_total"] = len(chips)
        state["chips_with_aicore_busy"] = sorted(
            [f"{c['npu']}/{c['chip']}" for c in chips if c["aicore_pct"] not in ("0", "0.0")])
        proc = subprocess.run(["npu-smi", "info", "-t", "proc-mem", "-i", "0", "-c", "0"],
                              capture_output=True, text=True, timeout=60).stdout
        if "No process" in proc:
            state["npu0_chip0_processes"] = 0
        else:
            rows = [ln for ln in proc.splitlines() if ln.strip().startswith("|")]
            state["npu0_chip0_processes"] = max(0, len(rows) - 2)
    except Exception as exc:  # noqa: BLE001 - 设备状态只是附加记录
        state["error"] = repr(exc)[:200]
    return state


out_prefix = ""  # 子进程原始 stdout / stderr 的落盘前缀，由 main() 设置


def _child(seq: int, kind: str, seed: int) -> dict:
    env = {**os.environ, "TRITON_PRINT_AUTOTUNING": "1"}
    before = _device_state()
    started = time.time()
    proc = subprocess.run([sys.executable, "-c", CHILD, str(seq), kind, str(seed)],
                          capture_output=True, text=True, timeout=1200, env=env)
    raw = Path(f"{out_prefix}.children")
    raw.mkdir(parents=True, exist_ok=True)
    stem = raw / f"S{seq}-{kind}-{seed}"
    stem.with_suffix(".out").write_text(proc.stdout)
    stem.with_suffix(".err").write_text(proc.stderr)
    record, crash = None, None
    for line in proc.stdout.splitlines():
        if line.startswith("PROBE_RESULT "):
            record = json.loads(line[len("PROBE_RESULT "):])
        elif line.startswith("PROBE_CRASH "):
            crash = json.loads(line[len("PROBE_CRASH "):])
    if record is None or crash is not None:
        tail = proc.stderr.strip().splitlines()
        record = {**(record or {"seq": seq, "dtype": kind, "seed": seed, "steps": {}}),
                  "child_crash": crash, "child_returncode": proc.returncode,
                  "child_error": tail[-1][:300] if tail else ""}
    record["autotune_selected"] = {
        "_flash_attn_bwd_dq_fused": _selected(proc.stdout, "_flash_attn_bwd_dq_fused"),
        "_flash_attn_bwd_dkv": _selected(proc.stdout, "_flash_attn_bwd_dkv"),
    }
    record["child_returncode"] = proc.returncode
    record["wall_seconds"] = round(time.time() - started, 1)
    record["device_state_before"] = before
    record["started_at"] = _datetime.datetime.fromtimestamp(started).astimezone().isoformat(timespec="seconds")
    return record


def _nonfinite(grad_stat: dict | None) -> bool:
    return not grad_stat or grad_stat["finite"] != grad_stat["numel"]


def _first_call_abnormal(record: dict) -> bool:
    call = record.get("steps", {}).get("call1") or {}
    return "grads" not in call or any(_nonfinite(call["grads"][n]) for n in ("dq", "dk", "dv"))


def _any_abnormal(record: dict) -> bool:
    if record.get("child_crash") or record.get("child_error") or record.get("child_returncode"):
        return True
    steps = record.get("steps", {})
    for key in ("call1", "call2_prefilled", "call3"):
        call = steps.get(key)
        if not isinstance(call, dict) or "grads" not in call or any(_nonfinite(call["grads"][n]) for n in ("dq", "dk", "dv")):
            return True
    sweep = steps.get("sweep_pinned_dq_configs")
    if not isinstance(sweep, list):
        return True
    return any(item.get("dq_nan") != 0 or item.get("error") for item in sweep)


def _environment() -> dict:
    code = ("import json, torch, torch_npu, triton, flag_gems;"
            "print(json.dumps({'torch': torch.__version__, 'torch_npu': torch_npu.__version__,"
            "'triton': triton.__version__, 'flag_gems': flag_gems.__version__,"
            "'device': str(torch.npu.get_device_name(0))}))")
    info = {"cpu_count": os.cpu_count(), "cpu_affinity": len(os.sched_getaffinity(0)),
            "host_loadavg_at_start": [round(x, 2) for x in os.getloadavg()]}
    try:
        info["cgroup_cpu_max"] = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
    except OSError:
        info["cgroup_cpu_max"] = None
    try:
        return {**info, **json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                                                    timeout=300).stdout.strip().splitlines()[-1])}
    except Exception as exc:  # noqa: BLE001
        return {**info, "error": repr(exc)[:200]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--base-seed", type=int, default=BASE_SEED)
    ap.add_argument("--seqs", default=",".join(map(str, SEQS)))
    ap.add_argument("--dtypes", default=",".join(DTYPES))
    ap.add_argument("--round", default="run")
    ap.add_argument("--watch-minutes", type=float, default=0.0,
                    help=">0 时进入值守模式：S=32 的 fp16/fp32 交替、种子持续递增，直到时长用完")
    args = ap.parse_args()
    global out_prefix
    seqs = [int(x) for x in args.seqs.split(",")]
    dtypes = args.dtypes.split(",")
    started = _datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    runs: list[dict] = []
    out = Path(args.out)
    out_prefix = str(out)

    def flush(finished: str | None = None) -> dict:
        summary = []
        watched = [(32, "fp16"), (32, "fp32")] if watch else [(q, k) for q in seqs for k in dtypes]
        for seq, kind in watched:
                group = [r for r in runs if r["seq"] == seq and r["dtype"] == kind]
                selected: dict[str, dict] = {}
                for r in group:
                    cfg = r["autotune_selected"]["_flash_attn_bwd_dq_fused"]
                    key = json.dumps(cfg)
                    cell = selected.setdefault(key, {"selected": 0, "first_call_abnormal": 0})
                    cell["selected"] += 1
                    cell["first_call_abnormal"] += int(_first_call_abnormal(r))
                finite_err = [r["steps"]["call1"]["max_abs_err_vs_cpu_fp64"] for r in group
                              if isinstance(r["steps"].get("call1"), dict)
                              and r["steps"]["call1"].get("max_abs_err_vs_cpu_fp64")
                              and r["steps"]["call1"]["max_abs_err_vs_cpu_fp64"].get("dq") is not None]
                summary.append({
                    "seq": seq, "dtype": kind, "processes": len(group),
                    "first_call_abnormal": sum(1 for r in group if _first_call_abnormal(r)),
                    "abnormal_any_step": sum(1 for r in group if _any_abnormal(r)),
                    "child_errors": [{"seed": r["seed"], "returncode": r.get("child_returncode"),
                                      "error": r.get("child_error"), "crash": bool(r.get("child_crash"))}
                                     for r in group if r.get("child_error") or r.get("child_crash")],
                    "dq_config_selected_on_first_call": selected,
                    "max_abs_err_vs_cpu_fp64_when_finite": {
                        n: max((e[n] for e in finite_err if e[n] is not None), default=None)
                        for n in ("dq", "dk", "dv")},
                })
        sweep_table: dict[str, dict] = {}
        for r in runs:
            sweep = r["steps"].get("sweep_pinned_dq_configs")
            if not isinstance(sweep, list):
                continue
            for item in sweep:
                key = f"S={r['seq']} {r['dtype']} {item['config']}"
                cell = sweep_table.setdefault(key, {"runs": 0, "dq_nan_runs": 0, "dq_unwritten_runs": 0,
                                                    "errors": 0, "max_dq_unwritten": 0, "max_D_unwritten": 0})
                cell["runs"] += 1
                cell["dq_nan_runs"] += int(item.get("dq_nan", 0) > 0)
                cell["dq_unwritten_runs"] += int(item.get("dq_unwritten_sentinel", 0) > 0)
                cell["errors"] += int("error" in item)
                cell["max_dq_unwritten"] = max(cell["max_dq_unwritten"], item.get("dq_unwritten_sentinel", 0))
                cell["max_D_unwritten"] = max(cell["max_D_unwritten"], item.get("D_unwritten_sentinel", 0))
        payload = {
            "kind": "flaggems-efficient-attention-backward-short-seq-dq-nan-tracking",
            "issue": 86, "records_only_no_verdict": True, "round": args.round,
            "started_at": started, "finished_at": finished or "incomplete",
            "environment": {**_environment(), "device_index_mapping": "npu:0 = NPU 0 chip 0"},
            "scope": "FlagGems 5.3.5 function calls only; no candidate package; new process per run; "
                     "autotune not pinned on the first call",
            "shape": {"batch": B, "heads": H, "head_dim": D, "is_causal": False},
            "protocol": {
                "seeds": f"{args.base_seed} + run - 1",
                "call1": "public function, autotune unpinned, no prefill (same as the first tracking round)",
                "call2": "public function after empty_cache + prefilling a freed 4M-element block with 1e4; "
                         "dq_elements_equal_sentinel counts positions the kernel did not write",
                "call3": "public function again",
                "sweep": "direct launch of _flash_attn_bwd_dq_fused, each of the 10 configs pinned once, "
                         "dQ and D prefilled with 1e4",
                "failures": "a child that exits non-zero or crashes outside the guarded steps is recorded "
                            "with its return code and the last stderr line; raw streams stay beside the JSON",
            },
            "summary": summary,
            "pinned_config_sweep": sweep_table,
            "runs": runs,
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        return payload

    import itertools
    watch = args.watch_minutes > 0
    end = time.time() + args.watch_minutes * 60 if watch else None
    cells = (itertools.cycle([(32, "fp16"), (32, "fp32")]) if watch
             else [(q, k) for q in seqs for k in dtypes])
    counter = itertools.count(1)
    prev_hbm = None

    def trial_cells():
        """值守模式：S=32 的 fp16/fp32 交替、种子持续递增，直到时长用完；常规模式：按矩阵各跑一遍。"""
        if not watch:
            for seq, kind in cells:
                yield seq, kind, 1
            return
        while time.time() < end:
            seq, kind = next(cells)
            yield seq, kind, next(counter)

    for seq, kind, run in trial_cells():
        seed = args.base_seed + run - 1
        try:
            record = _child(seq, kind, seed)
        except Exception as exc:  # noqa: BLE001 - 值守模式下单次失败不终止
            record = {"seq": seq, "dtype": kind, "seed": seed, "steps": {},
                      "child_returncode": None, "child_error": f"parent: {exc!r}"[:300],
                      "autotune_selected": {"_flash_attn_bwd_dq_fused": None, "_flash_attn_bwd_dkv": None},
                      "wall_seconds": None,
                      "device_state_before": _device_state(),
                      "started_at": _datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
        record["run"] = run
        if watch:
            hbm = int((record["device_state_before"].get("npu0_chip0") or {}).get("hbm_used_mb") or 0)
            record["hbm_used_mb_before"] = hbm
            record["hbm_delta_mb_from_prev"] = None if prev_hbm is None else hbm - prev_hbm
            prev_hbm = hbm
        runs.append(record)
        print(f"S={seq} {kind} run={run} seed={seed} first_call_abnormal={_first_call_abnormal(record)} "
              f"any_abnormal={_any_abnormal(record)} rc={record['child_returncode']} "
              f"{record['wall_seconds']}s selected={record['autotune_selected']['_flash_attn_bwd_dq_fused']} "
              + (f"hbm={record.get('hbm_used_mb_before')}Δ{record.get('hbm_delta_mb_from_prev')}MB " if watch else "")
              + (f"CHILD_ERROR={record.get('child_error')!r}" if record.get("child_error") else ""), flush=True)
        flush()
    payload = flush(_datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
    print("PROBE_JSON " + str(out))
    print(json.dumps(payload["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
