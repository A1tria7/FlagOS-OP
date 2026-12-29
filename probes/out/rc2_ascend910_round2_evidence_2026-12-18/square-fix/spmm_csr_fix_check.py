#!/usr/bin/env python3
"""修复后单跑：原始 CSR + ``square().mean()`` 小训练步（issue #86 管理方复审第 3 项）。

把官方候选 wheel 装进可丢弃 venv（pip 参数与交接包 ``installed_checks.py`` 相同），
在默认全量 ``flag_gems.enable()`` 下用 ``verify_installed.py`` 的原始输入跑 spmm 消费者：
``torch.sparse.mm(CSR, rhs)`` 由 wheel 的 ``aten::_sparse_mm`` 接管，loss 为 ``out.square().mean()``。
两组各在一个新进程里跑：

  enable_shared  共享的已安装 FlagGems（未打补丁），修复前对照
  enable_fix     与已安装版本逐字节一致的隔离副本打补丁后的 FlagGems

每组记录 ``_sparse_mm`` 命中增量、out / loss / dvalues / dRHS，以及它们对 CPU fp64 的
最大绝对误差、非零数与有限性；并记录实际加载的 FlagGems 文件与 SHA256。最后卸载并核对
``aten::_sparse_mm`` 调度表恢复到安装前。

用法:
  <任意 python3> spmm_csr_fix_check.py --venv-python <可丢弃 venv 的 python> \
      --wheel <官方 wheel> --loaded-copy <打补丁后的隔离副本目录> --out <输出 json>
"""
from __future__ import annotations

import argparse
import datetime as _datetime
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

DEVICE = "npu:0"
VALUES = [.2, -.3, .4, .5]
COL = [0, 2, 1, 2]
ROWS = [0, 0, 1, 2]
RHS = [math.sin(i * .37 + .19) * .1 for i in range(12)]
GROUPS = ("enable_shared", "enable_fix")

CHILD = r'''
import hashlib, json, sys
from pathlib import Path
group, fix_path = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None)
import math
import torch, torch_npu
if fix_path:
    sys.path.insert(0, fix_path)
import flag_gems, flagos_op
pkg = Path(flag_gems.__file__).parent
rec = {"group": group, "flag_gems_file": flag_gems.__file__,
       "sha256": {n: hashlib.sha256((pkg / n).read_bytes()).hexdigest() for n in ("__init__.py", "ops/square.py")},
       "flagos_op_file": getattr(flagos_op, "__file__", None),
       "status_after_import": {"attached": flagos_op.status()["attached"], "operators": sorted(flagos_op.status()["operators"])}}
table_before = torch._C._dispatch_dump_table("aten::_sparse_mm")
flag_gems.enable()
st = flagos_op.status()
rec["status_after_enable"] = {"attached": st["attached"],
                              "_sparse_mm": {k: st["operators"].get("_sparse_mm", {}).get(k) for k in ("state", "registered_keys", "hits", "failures", "fallbacks")}}
device = "npu:0"
def tensor(*shape):
    values = [math.sin(i * .37 + .19) * .1 for i in range(math.prod(shape))]
    return torch.tensor(values, dtype=torch.float32, device="cpu").reshape(shape).to(device)
crow = torch.tensor([0, 2, 3, 4], dtype=torch.int64, device=device)
col = torch.tensor([0, 2, 1, 2], dtype=torch.int64, device=device)
values = torch.tensor(@@VALUES@@, device=device, requires_grad=True)
rhs = tensor(3, 4).requires_grad_(True)
before = flagos_op.status()["operators"]["_sparse_mm"]["hits"]
try:
    sparse = torch.sparse_csr_tensor(crow, col, values, size=(3, 3), device=device)
    out = torch.sparse.mm(sparse, rhs)
    loss = out.square().mean()
    dvalues, drhs = torch.autograd.grad(loss, (values, rhs))
    torch.npu.synchronize()
    after = flagos_op.status()["operators"]["_sparse_mm"]
    rec["consumer"] = {"status": "ok", "hits_before": before, "hits_after": after["hits"], "hits_delta": after["hits"] - before,
                       "failures": after["failures"], "fallbacks": after["fallbacks"],
                       "out": out.detach().float().cpu().tolist(), "loss": float(loss.item()),
                       "dvalues": dvalues.detach().float().cpu().tolist(), "dRHS": drhs.detach().float().cpu().reshape(3, 4).tolist(),
                       "out_grad_fn": type(out.grad_fn).__name__ if out.grad_fn is not None else None,
                       "loss_grad_fn": type(loss.grad_fn).__name__ if loss.grad_fn is not None else None}
except Exception as exc:
    rec["consumer"] = {"status": "error", "hits_before": before,
                       "hits_after": flagos_op.status()["operators"]["_sparse_mm"]["hits"],
                       "error": type(exc).__name__ + ": " + str(exc)[:200]}
rec["_sparse_mm_table_sha256_after_enable"] = hashlib.sha256(torch._C._dispatch_dump_table("aten::_sparse_mm").encode()).hexdigest()
print("PROBE_RESULT " + json.dumps(rec))
'''

TABLE_SHA = r'''
import hashlib, torch, torch_npu
print("TABLE_SHA " + hashlib.sha256(torch._C._dispatch_dump_table("aten::_sparse_mm").encode()).hexdigest())
'''


def _flatten(value):
    if isinstance(value, (int, float)):
        return [float(value)]
    return [x for item in value for x in _flatten(item)]


def _cpu_fp64_reference():
    import torch
    dense = torch.zeros((3, 3), dtype=torch.float64)
    dense[ROWS, COL] = torch.tensor(VALUES, dtype=torch.float64)
    rhs64 = torch.tensor(RHS, dtype=torch.float64).reshape(3, 4)
    out = dense @ rhs64
    return {"out": out.tolist(), "loss": float(out.square().mean().item()),
            "dvalues": [(2 * out[r] / 12 * rhs64[c]).sum().item() for r, c in zip(ROWS, COL)],
            "dRHS": (dense.t() @ (2 * out / 12)).tolist()}


def _compare(consumer, reference):
    return {name: {"max_abs_err": max(abs(a - b) for a, b in zip(_flatten(consumer[name]), _flatten(reference[name]))),
                   "nonzero": sum(1 for a in _flatten(consumer[name]) if a != 0.0), "numel": len(_flatten(consumer[name])),
                   "finite": all(math.isfinite(a) for a in _flatten(consumer[name]))}
            for name in ("out", "loss", "dvalues", "dRHS")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--venv-python", required=True)
    ap.add_argument("--wheel", required=True)
    ap.add_argument("--loaded-copy")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    venv_python, wheel = str(Path(args.venv_python).absolute()), str(Path(args.wheel).resolve())
    # Ask the venv interpreter itself: resolving symlinks would follow bin/python to the system interpreter.
    prefix = subprocess.run([venv_python, "-I", "-c", "import sys; print(sys.prefix)"],
                            capture_output=True, text=True, check=True).stdout.strip()
    if prefix == sys.prefix or not Path(prefix, "pyvenv.cfg").is_file():
        raise SystemExit(f"refusing to install: {prefix!r} is not a virtual environment prefix")
    wheel_sha = hashlib.sha256(Path(wheel).read_bytes()).hexdigest()
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "PYTHONOPTIMIZE", "PIP_TARGET",
                        "PIP_PREFIX", "PIP_USER", "PIP_CONFIG_FILE", "FLAGOS_OP_DISABLE")}
    env.update(PYTHONNOUSERSITE="1", PIP_NO_INDEX="1", PIP_NO_DEPS="1", PIP_USER="0", FLAGOS_OP_DISABLE="0")
    report = {"kind": "spmm-csr-square-loss-fix-check", "issue": 86, "records_only_no_verdict": True,
              "ran_at": _datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
              "wheel": {"file": Path(wheel).name, "sha256": wheel_sha},
              "input": {"crow": [0, 2, 3, 4], "col": COL, "values": VALUES, "rhs": RHS, "rhs_rule": "sin(i*.37+.19)*.1",
                        "loss": "out.square().mean()", "enable": "default flag_gems.enable()"},
              "steps": [], "groups": []}

    def run(name, command, timeout=900):
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=env)
        def sanitize(text):
            for real, token in ((prefix, "<venv>"), (wheel, "<wheel>"), (sys.prefix, "<sys.prefix>"),
                                (str(Path(args.loaded_copy).resolve()) if args.loaded_copy else "\0", "<loaded-copy>")):
                text = text.replace(real, token)
            return text
        entry = {"name": name, "command": [sanitize(c) for c in command], "returncode": proc.returncode}
        text = sanitize(proc.stdout + proc.stderr)
        entry["output_tail"] = "\n".join(l for l in text.strip().splitlines() if "Warning" not in l and "warn(" not in l)[-1200:]
        report["steps"].append(entry)
        return proc

    pip = ["-m", "pip", "--isolated", "--disable-pip-version-check"]
    table0 = run("table-before-install", [venv_python, "-I", "-c", TABLE_SHA])
    sha0 = [l for l in table0.stdout.splitlines() if l.startswith("TABLE_SHA ")]
    run("clean-environment", [venv_python, "-I", "-c",
                              "import importlib.util\nassert importlib.util.find_spec('flagos_op') is None, 'flagos_op already installed'"])
    run("install", [venv_python, "-I", *pip, "install", "--no-user", "--no-index", "--no-deps", "--prefix", prefix, wheel])
    try:
        for group in GROUPS:
            child = CHILD
            for token, value in (("@@VALUES@@", VALUES),):
                child = child.replace(token, json.dumps(value))
            fix = str(Path(args.loaded_copy).resolve()) if group == "enable_fix" and args.loaded_copy else "-"
            if group == "enable_fix" and not args.loaded_copy:
                continue
            proc = run(f"consumer-{group}", [venv_python, "-I", "-c", child, group, fix], timeout=1200)
            record = None
            for line in proc.stdout.splitlines():
                if line.startswith("PROBE_RESULT "):
                    record = json.loads(line[len("PROBE_RESULT "):])
            if record is None:
                record = {"group": group, "child_returncode": proc.returncode}
            text = json.dumps(record, ensure_ascii=False)
            for real, token in ((prefix, "<venv>"), (sys.prefix, "<sys.prefix>"),
                                (str(Path(args.loaded_copy).resolve()) if args.loaded_copy else "\0", "<loaded-copy>")):
                text = text.replace(real, token)
            record = json.loads(text)
            if record.get("consumer", {}).get("status") == "ok":
                record["vs_cpu_fp64"] = _compare(record["consumer"], _cpu_fp64_reference())
            report["groups"].append(record)
            consumer = record.get("consumer", {})
            print(f"{group:14s} {consumer.get('status')} hits+{consumer.get('hits_delta')} "
                  f"{ {k: round(v['max_abs_err'], 12) for k, v in record.get('vs_cpu_fp64', {}).items()} }", flush=True)
    finally:
        run("uninstall", [venv_python, "-I", *pip, "uninstall", "-y", "flagos-op"])
        check = run("clean-after-uninstall", [venv_python, "-I", "-c",
                    "import importlib.util, sys\nsys.exit(0 if importlib.util.find_spec('flagos_op') is None else 3)"])
        table1 = run("table-after-uninstall", [venv_python, "-I", "-c", TABLE_SHA])
        sha1 = [l for l in table1.stdout.splitlines() if l.startswith("TABLE_SHA ")]
        report["cleanup"] = {"flagos_op_removed": check.returncode == 0,
                             "sparse_mm_table_sha256_before_install": sha0[0].split()[1] if sha0 else None,
                             "sparse_mm_table_sha256_after_uninstall": sha1[0].split()[1] if sha1 else None}
        report["cleanup"]["dispatcher_restored"] = (report["cleanup"]["sparse_mm_table_sha256_before_install"] ==
                                                    report["cleanup"]["sparse_mm_table_sha256_after_uninstall"])
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("cleanup:", report["cleanup"])
    print("PROBE_JSON " + str(Path(args.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
