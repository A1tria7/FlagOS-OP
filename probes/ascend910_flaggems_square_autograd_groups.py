#!/usr/bin/env python3
"""Ascend 910：非原地 ``aten::square`` 在 FlagGems 下反向断链的分组对照与补丁对照（issue #86）。

每组在新的子进程里运行，输入固定，只记录不判定。记录：

  - ``aten::square`` 的调度表，以及 ``square``、``square_``、``square.out`` 的后端键是否有 kernel
  - ``x.square()`` 的 ``grad_fn`` 类型与下游节点、``__torch_dispatch__`` 实际经过的算子、
    FlagGems 的 square kernel 是否被调用
  - ``d(x.square().mean())/dx`` 对 ``2x/N`` 的最大绝对误差；``pow(2)``、``x*x``、``mean``、``sum`` 作对照
  - ``square_``（非叶子、叶子）与 ``square.out``（需要梯度、不需要梯度）的独立结果
  - CPU 张量的 ``square()`` 梯度，用来检查 Autograd 别名键是否波及 CPU
  - 交接包官方输入的 spmm 消费者。本栈原生 CSR matmul 不可用，用与候选 SpMM 相同的 index_add
    组合做纯栈归因：out、loss、dvalues、dRHS 对 CPU fp64 的最大绝对误差、非零数与有限性

分组：

  native            不调用 flag_gems.enable()
  enable            flag_gems.enable()，共享的已安装 FlagGems
  enable_no_square  默认全量启用，只把非原地 square 移出注册集，即恢复原生分解
  fix               隔离副本（与已安装版本逐字节一致）打补丁后 flag_gems.enable()
  fix_include       同一隔离副本，with flag_gems.use_gems(include=["square"])
  upstream          上游 v5.3.5 标签源码，未打补丁，flag_gems.enable()
  upstream_fix      上游 v5.3.5 标签源码打同一补丁后 flag_gems.enable()

用法:
  python3 probes/ascend910_flaggems_square_autograd_groups.py \
      --loaded-copy <与已安装版本一致的隔离副本里的 flag_gems 目录> \
      --upstream-src <上游 v5.3.5 的 src 目录> \
      --upstream-fix-src <同一 src 打补丁后的目录>

输出里的路径一律替换为占位符。
输出: probes/out/ascend910_flaggems_square_autograd_groups_2026-12-22.json
"""
from __future__ import annotations

import argparse
import datetime as _datetime
import json
import math
import os
import subprocess
import sys
from pathlib import Path

OUT = (Path(__file__).resolve().parent / "out"
       / "ascend910_flaggems_square_autograd_groups_2026-12-22.json")
VALUES = [.2, -.3, .4, .5]
COL = [0, 2, 1, 2]
RHS = [math.sin(i * .37 + .19) * .1 for i in range(12)]
ROWS = [0, 0, 1, 2]

CHILD = r'''
import hashlib, json, sys
from pathlib import Path
group, flaggems_path = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None)
if flaggems_path:
    sys.path.insert(0, flaggems_path)
import torch, torch_npu
import flag_gems
import flag_gems.ops.square  # noqa: F401  包属性被同名函数遮蔽, 模块从 sys.modules 取
square_module = sys.modules["flag_gems.ops.square"]

pkg = Path(flag_gems.__file__).parent
rec = {"group": group, "environment": {
    "torch": str(torch.__version__), "torch_npu": torch_npu.__version__,
    "model": str(torch.npu.get_device_name(0)), "device": "npu:0",
    "flag_gems_version": getattr(flag_gems, "__version__", None),
    "flag_gems_file": flag_gems.__file__,
    "sha256": {name: hashlib.sha256((pkg / name).read_bytes()).hexdigest()
               for name in ("__init__.py", "ops/square.py")}}}

calls = {"square_func": 0}
_real = square_module.square_func
def _counting(*args, **kwargs):
    calls["square_func"] += 1
    return _real(*args, **kwargs)
square_module.square_func = _counting

from flag_gems.config import resolve_user_setting
default_exclude = list(resolve_user_setting(None, "exclude"))
if group in ("enable", "fix", "upstream", "upstream_fix"):
    flag_gems.enable()
    mode = "flag_gems.enable()"
elif group == "enable_no_square":
    flag_gems.enable(unused=default_exclude + ["square"])
    mode = 'flag_gems.enable(unused=default_exclude + ["square"])'
else:
    mode = "none" if group == "native" else 'with flag_gems.use_gems(include=["square"])'
rec["mode"] = mode
rec["default_exclude"] = default_exclude

def has_kernel(name, key):
    return bool(torch._C._dispatch_has_kernel_for_dispatch_key(name, key))
from torch.utils._python_dispatch import TorchDispatchMode
class Recorder(TorchDispatchMode):
    def __init__(self):
        self.ops = []
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func))
        return func(*args, **(kwargs or {}))

def grad_of(fn, x, expected):
    before = calls["square_func"]
    try:
        y = fn(x)
    except Exception as exc:
        return {"status": "error", "error": type(exc).__name__ + ": " + str(exc)[:140]}
    info = {"requires_grad": bool(y.requires_grad),
            "grad_fn": type(y.grad_fn).__name__ if y.grad_fn is not None else None,
            "next_functions": [type(f).__name__ for f, _ in (y.grad_fn.next_functions if y.grad_fn is not None else [])],
            "flag_gems_square_kernel_calls": calls["square_func"] - before}
    try:
        g, = torch.autograd.grad(y, x, allow_unused=True)
    except Exception as exc:
        info.update(grad_status="error", grad_error=type(exc).__name__ + ": " + str(exc)[:140])
        return info
    if g is None:
        info.update(grad_status="not used in graph")
        return info
    g = g.detach().float().cpu()
    info.update(grad_status="ok", grad_finite=bool(torch.isfinite(g).all()),
                grad_nonzero=int((g != 0).sum()),
                grad_max_abs_err_vs_expected=float((g - expected).abs().max().item()))
    return info

def body():
    rec["dispatch"] = {name: {"PrivateUse1_kernel": has_kernel(name, "PrivateUse1"),
                             "table": torch._C._dispatch_dump_table(name)}
                      for name in ("aten::square", "aten::square_", "aten::square.out")}
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(4, 5, generator=gen).to("npu:0").requires_grad_(True)
    n = x.numel()
    xf = x.detach().float().cpu()
    ones = torch.ones_like(xf)
    out = {}
    with Recorder() as seen:
        y = x.square()
    out["ops_seen_for_square"] = seen.ops
    out["square_value_max_abs_err_vs_x_mul_x"] = float((y.detach().float().cpu() - xf * xf).abs().max().item())
    out["square_grad_fn"] = type(y.grad_fn).__name__ if y.grad_fn is not None else None
    out["square_next_functions"] = [type(f).__name__ for f, _ in (y.grad_fn.next_functions if y.grad_fn is not None else [])]
    out["d_square_mean_dx"] = grad_of(lambda t: t.square().mean(), x, 2 * xf / n)
    out["d_pow2_mean_dx"] = grad_of(lambda t: t.pow(2).mean(), x, 2 * xf / n)
    out["d_x_mul_x_mean_dx"] = grad_of(lambda t: (t * t).mean(), x, 2 * xf / n)
    out["d_mean_dx"] = grad_of(lambda t: t.mean(), x, ones / n)
    out["d_sum_dx"] = grad_of(lambda t: t.sum(), x, ones)

    try:
        z = (x * 2).square_()
        g, = torch.autograd.grad(z.mean(), x)
        g = g.detach().float().cpu()
        out["square_inplace_nonleaf"] = {
            "status": "ok", "grad_finite": bool(torch.isfinite(g).all()), "grad_nonzero": int((g != 0).sum()),
            "grad_max_abs_err_vs_8x_over_n": float((g - 8 * xf / n).abs().max().item()),
            "grad_fn": type(z.grad_fn).__name__ if z.grad_fn is not None else None}
    except Exception as exc:
        out["square_inplace_nonleaf"] = {"status": "error", "error": type(exc).__name__ + ": " + str(exc)[:140]}
    leaf = x.detach().clone().requires_grad_(True)
    try:
        leaf.square_()
        torch.npu.synchronize()
        out["square_inplace_leaf"] = {"status": "no error", "leaf_values_changed": not bool(torch.equal(leaf.detach(), x.detach())),
                                      "leaf_requires_grad": bool(leaf.requires_grad)}
    except Exception as exc:
        out["square_inplace_leaf"] = {"status": "error", "error": type(exc).__name__ + ": " + str(exc)[:140]}

    o = torch.empty_like(x)
    try:
        torch.square(x, out=o)
        out["square_out_requires_grad"] = {"status": "no error", "out_requires_grad": bool(o.requires_grad),
                                           "grad_fn": type(o.grad_fn).__name__ if o.grad_fn is not None else None}
    except Exception as exc:
        out["square_out_requires_grad"] = {"status": "error", "error": type(exc).__name__ + ": " + str(exc)[:140]}
    xd = x.detach()
    o2 = torch.empty_like(xd)
    torch.square(xd, out=o2)
    out["square_out_no_grad_value_max_abs_err_vs_x_mul_x"] = float((o2.float().cpu() - xf * xf).abs().max().item())

    xc = torch.randn(4, 5, generator=gen).requires_grad_(True)
    try:
        g, = torch.autograd.grad(xc.square().mean(), xc)
        out["cpu_square_grad"] = {"status": "ok", "max_abs_err_vs_2x_over_n": float((g - 2 * xc.detach() / n).abs().max().item())}
    except Exception as exc:
        out["cpu_square_grad"] = {"status": "error", "error": type(exc).__name__ + ": " + str(exc)[:140]}

    values = torch.tensor(@@VALUES@@, device="npu:0", requires_grad=True)
    rhs = torch.tensor(@@RHS@@, device="npu:0", dtype=torch.float32).reshape(3, 4).requires_grad_(True)
    rows = torch.tensor(@@ROWS@@, dtype=torch.int64, device="npu:0")
    col = torch.tensor(@@COL@@, dtype=torch.int64, device="npu:0")
    before = calls["square_func"]
    try:
        spmm_out = torch.zeros((3, 4), device="npu:0")
        spmm_out.index_add_(0, rows, values.float().unsqueeze(1) * rhs.float().index_select(0, col))
        loss = spmm_out.square().mean()
        dvalues, drhs = torch.autograd.grad(loss, (values, rhs))
        torch.npu.synchronize()
        out["spmm_consumer"] = {
            "status": "ok", "out": spmm_out.detach().float().cpu().tolist(), "loss": float(loss.item()),
            "dvalues": dvalues.detach().float().cpu().tolist(),
            "dRHS": drhs.detach().float().cpu().reshape(3, 4).tolist(),
            "flag_gems_square_kernel_calls": calls["square_func"] - before}
    except Exception as exc:
        out["spmm_consumer"] = {"status": "error", "error": type(exc).__name__ + ": " + str(exc)[:160]}
    return out

if group == "fix_include":
    with flag_gems.use_gems(include=["square"]):
        rec["result"] = body()
else:
    rec["result"] = body()
print("PROBE_RESULT " + json.dumps(rec))
'''


def _template():
    text = CHILD
    for token, value in (("@@VALUES@@", VALUES), ("@@RHS@@", RHS), ("@@ROWS@@", ROWS), ("@@COL@@", COL)):
        text = text.replace(token, json.dumps(value))
    return text


def _cpu_fp64_reference():
    import torch
    dense = torch.zeros((3, 3), dtype=torch.float64)
    values64 = torch.tensor(VALUES, dtype=torch.float64)
    dense[ROWS, COL] = values64
    rhs64 = torch.tensor(RHS, dtype=torch.float64).reshape(3, 4)
    out = dense @ rhs64
    loss = out.square().mean()
    dvalues = [(2 * out[r] / 12 * rhs64[c]).sum().item() for r, c in zip(ROWS, COL)]
    drhs = dense.t() @ (2 * out / 12)
    return {"out": out.tolist(), "loss": float(loss.item()), "dvalues": dvalues, "dRHS": drhs.tolist()}


def _flatten(value):
    if isinstance(value, (int, float)):
        return [float(value)]
    return [x for item in value for x in _flatten(item)]


def _compare(consumer, reference):
    result = {}
    for name in ("out", "loss", "dvalues", "dRHS"):
        got, ref = _flatten(consumer[name]), _flatten(reference[name])
        result[name] = {"max_abs_err": max(abs(a - b) for a, b in zip(got, ref)),
                        "nonzero": sum(1 for a in got if a != 0.0), "numel": len(got),
                        "finite": all(math.isfinite(a) for a in got)}
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--loaded-copy")
    ap.add_argument("--upstream-src")
    ap.add_argument("--upstream-fix-src")
    args = ap.parse_args()
    paths = {"fix": args.loaded_copy, "fix_include": args.loaded_copy,
             "upstream": args.upstream_src, "upstream_fix": args.upstream_fix_src}
    groups = [g for g in ("native", "enable", "enable_no_square", "fix", "fix_include", "upstream", "upstream_fix")
              if paths.get(g, "-") is not None]
    placeholders = {"<loaded-copy>": args.loaded_copy, "<upstream-src>": args.upstream_src,
                    "<upstream-fix-src>": args.upstream_fix_src, "<sys.prefix>": sys.prefix,
                    "<workdir>": str(Path(args.out).resolve().parents[2])}

    def sanitize(value):
        text = json.dumps(value, ensure_ascii=False)
        for token, real in placeholders.items():
            if real:
                text = text.replace(real, token)
        return json.loads(text)

    reference = _cpu_fp64_reference()
    records = []
    for group in groups:
        env = {**os.environ, "TRITON_PRINT_AUTOTUNING": "0"}
        proc = subprocess.run([sys.executable, "-c", _template(), group, paths.get(group) or "-"],
                              capture_output=True, text=True, timeout=1200, env=env)
        record = None
        for line in proc.stdout.splitlines():
            if line.startswith("PROBE_RESULT "):
                record = json.loads(line[len("PROBE_RESULT "):])
        if record is None:
            tail = proc.stderr.strip().splitlines()
            record = {"group": group, "child_returncode": proc.returncode,
                      "child_error": tail[-1][:200] if tail else ""}
        record = sanitize(record)
        consumer = record.get("result", {}).get("spmm_consumer")
        if consumer and consumer.get("status") == "ok":
            record["spmm_consumer_vs_cpu_fp64"] = _compare(consumer, reference)
        records.append(record)
        result = record.get("result", {})
        square = result.get("d_square_mean_dx", {})
        print(f"{group:16s} square: grad_fn={result.get('square_grad_fn')} grad={square.get('grad_status')} "
              f"err={square.get('grad_max_abs_err_vs_expected')} ops={result.get('ops_seen_for_square')} "
              f"spmm={record.get('spmm_consumer_vs_cpu_fp64', {}).get('dvalues', {}).get('max_abs_err') if record.get('spmm_consumer_vs_cpu_fp64') else result.get('spmm_consumer', {}).get('error', '')}",
              flush=True)
    payload = {
        "kind": "flaggems-square-autograd-groups",
        "issue": 86, "records_only_no_verdict": True,
        "ran_at": _datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "input": {"x": "randn(4, 5), seed 7, fp32, npu:0", "spmm": {"crow": [0, 2, 3, 4], "col": COL, "values": VALUES, "rhs": RHS},
                  "spmm_matmul": "index_add composition identical to the candidate SpMM (native CSR matmul unavailable on this stack)",
                  "loss": "out.square().mean() under default full enable"},
        "cpu_fp64_reference": reference,
        "records": records,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print("PROBE_JSON " + str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
