"""Collect Matmul-only records with a fresh child per case, outside the checkout."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata as md
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from common import perf
from common.device import load_profile
from ops.matmul.script.perf_common import perf_cases


def measure(case, profile, folder):
    import torch
    import torch_mlu  # noqa: F401

    assert torch.mlu.device_count() == 1
    assert (case.warmup, case.iters) == (20, 100)
    perf.RUN_DIR = folder
    # Use the shared timer and the exact PerfCase. Read distribution metadata
    # without importing other frameworks (which can install dispatch overrides).
    fn = case.make_fn(profile)
    ms = perf.bench(fn, warmup=case.warmup, iters=case.iters, device=profile.torch_device)
    metrics = {"latency_ms": round(ms, 6), **case.derived(ms)}
    commit, dirty = perf.git_state()
    env = {name: md.version(name) for name in ("torch", "torch_mlu", "triton", "flag_gems")}
    rec = perf.PerfRecord(case.case_id, case.group, case.level, profile.name, metrics,
                          case.warmup, case.iters, datetime.now(timezone.utc).isoformat(),
                          commit, dirty, env)
    dest = perf.save_run_record(rec)
    print(os.getpid(), dest.name, rec.metrics, flush=True)


def main():
    import torch
    import torch_mlu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", action="store_true",
                        help="Freeze a local comparison candidate, never update the archive")
    parser.add_argument("--case", action="append")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    import triton  # noqa: F401
    from ops.matmul.kernel.backends import mlu590  # noqa: F401

    profile = load_profile("mlu590")
    profile.raw["perf_implementations"] = ["backend", "native"]
    cases = perf_cases(profile)
    if len(cases) != 144 or len({c.case_id for c in cases}) != 144:
        raise RuntimeError("unexpected MLU workload coverage")
    if args.case:
        cases = [c for c in cases if c.case_id in args.case]
        if set(args.case) != {c.case_id for c in cases}:
            parser.error("unknown case")
    if args.limit:
        cases = cases[:args.limit]
    if args.reference and len(cases) != 144:
        parser.error("a reference requires a complete matrix")
    args.out.mkdir(parents=True, exist_ok=False)
    # Preload only the CPU-side Python modules. No device context, allocator,
    # input or timed function is shared by two measurements.
    ctx = mp.get_context("fork")
    failures = []
    for case in cases:
        if torch.mlu.is_initialized():
            raise RuntimeError("refuse to fork an initialized MLU runtime")
        p = ctx.Process(target=measure, args=(case, profile, args.out))
        p.start()
        p.join(180)
        if p.is_alive():
            p.kill()
            p.join()
        with (args.out / "children.jsonl").open("a") as f:
            print(json.dumps(dict(pid=p.pid, rc=p.exitcode, case=case.case_id,
                                  finished=time.time())), file=f)
        if p.exitcode:
            failures.append(case.case_id)
            if len(failures) >= 3:
                break
    perf.RUN_DIR = args.out
    records = perf.load_run_records(profile.name)
    if failures or len(records) != len(cases):
        raise RuntimeError((failures, len(records), len(cases)))
    if args.reference:
        perf.PERF_DIR = args.out / "candidate"
        perf.save_baseline_dicts(profile.name, records, merge=False)
    print("completed", len(records))


if __name__ == "__main__":
    main()
