#!/usr/bin/env python3
"""Ascend 910 FlagGems 5.3.5 全量 enable() 下 Tensor.square() 反向断链的最小复现（issue #86）。

只用 FlagGems 5.3.5，不经过候选包。只记录，不判定。输入固定，分“原生”和
``flag_gems.enable()`` 两个状态各跑一遍：

  1. 最小复现与对照：``x.square().mean()``、``x.pow(2).mean()``、``(x * x).mean()``、
     ``x.mean()``、``x.sum()`` 对 x 求梯度，记录梯度绝对值之和或失败原因。
  2. 交接包 spmm 消费者（原始 CSR、square loss、默认全量启用）：记录 out、loss、
     dvalues、dRHS 或失败原因。

用法: python3 probes/ascend910_flaggems_square_autograd_probe.py
输出: probes/out/ascend910_flaggems_square_autograd_probe_2026-12-18.json
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import flag_gems

OUT = (Path(__file__).resolve().parent / "out"
       / "ascend910_flaggems_square_autograd_probe_2026-12-18.json")
DEVICE = "npu:0"
CASES = (
    ("x.square().mean()", lambda t: t.square().mean()),
    ("x.pow(2).mean()", lambda t: t.pow(2).mean()),
    ("(x * x).mean()", lambda t: (t * t).mean()),
    ("x.mean()", lambda t: t.mean()),
    ("x.sum()", lambda t: t.sum()),
    ("x.pow(2).sum()", lambda t: t.pow(2).sum()),
)
MARK = "One of the differentiated Tensors appears to not have been used in the graph"


def _grad_status(fn, base):
    x = base.clone().requires_grad_(True)
    try:
        grad, = torch.autograd.grad(fn(x), x, allow_unused=True)
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "detail": f"{type(exc).__name__}: {str(exc)[:160]}"}
    if grad is None:
        return {"status": MARK}
    total = float(grad.abs().sum().item())
    return {"status": "ok" if total > 0 else "zero", "grad_abs_sum": total}


def _csr_native_status(crow, col, values_list, rhs_list):
    values = torch.tensor(values_list, device=DEVICE)
    rhs = torch.tensor(rhs_list, device=DEVICE, dtype=torch.float32).reshape(3, 4)
    sparse = torch.sparse_csr_tensor(crow, col, values, size=(3, 3), device=DEVICE)
    try:
        torch.sparse.mm(sparse, rhs)
        torch.npu.synchronize()
        return {"status": "available"}
    except Exception as exc:  # noqa: BLE001
        return {"status": "unavailable", "detail": f"{type(exc).__name__}: {str(exc)[:160]}"}


def _spmm_consumer(values_list, rhs_list):
    """与候选 SpMM 相同的 index_add 组合（替代本栈原生不可用的 CSR matmul）。"""
    values = torch.tensor(values_list, device=DEVICE, requires_grad=True)
    rhs = torch.tensor(rhs_list, device=DEVICE, dtype=torch.float32).reshape(3, 4).requires_grad_(True)
    rows = torch.tensor([0, 0, 1, 2], dtype=torch.int64, device=DEVICE)
    col = torch.tensor([0, 2, 1, 2], dtype=torch.int64, device=DEVICE)
    out = torch.zeros((3, 4), device=DEVICE)
    out.index_add_(0, rows, values.float().unsqueeze(1) * rhs.float().index_select(0, col))
    loss = out.square().mean()
    dvalues, drhs = torch.autograd.grad(loss, (values, rhs))
    torch.npu.synchronize()
    return {
        "out": out.detach().float().cpu().tolist(),
        "loss": float(loss.item()),
        "dvalues": dvalues.detach().float().cpu().tolist(),
        "dRHS": drhs.detach().float().cpu().tolist(),
    }


def _dense_reference(values_list, rhs_list):
    rows, cols = [0, 0, 1, 2], [0, 2, 1, 2]
    dense = torch.zeros((3, 3), dtype=torch.float64)
    dense[rows, cols] = torch.tensor(values_list, dtype=torch.float64)
    rhs = torch.tensor(rhs_list, dtype=torch.float64).reshape(3, 4).requires_grad_(True)
    values = dense[rows, cols].detach().clone().requires_grad_(True)
    mat = torch.zeros((3, 3), dtype=torch.float64)
    mat = mat.index_put((torch.tensor(rows), torch.tensor(cols)), values)
    out = mat @ rhs
    loss = out.square().mean()
    dvalues, drhs = torch.autograd.grad(loss, (values, rhs))
    return {"out": out.detach().tolist(), "loss": float(loss.item()),
            "dvalues": dvalues.detach().tolist(), "dRHS": drhs.detach().tolist()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    generator = torch.Generator().manual_seed(7)
    base = torch.randn(3, 4, generator=generator).to(DEVICE)
    crow = torch.tensor([0, 2, 3, 4], dtype=torch.int64, device=DEVICE)
    col = torch.tensor([0, 2, 1, 2], dtype=torch.int64, device=DEVICE)
    values_list, rhs_list = [.2, -.3, .4, .5], [.11, -.21, .31, .05, .42, -.13, .27, .36, -.08, .19, -.44, .29]

    def state():
        record = {"grad_cases": {name: _grad_status(fn, base) for name, fn in CASES}}
        try:
            record["spmm_consumer"] = _spmm_consumer(values_list, rhs_list)
        except Exception as exc:  # noqa: BLE001
            record["spmm_consumer"] = {"status": "error",
                                       "detail": f"{type(exc).__name__}: {str(exc)[:200]}"}
        return record

    torch.npu.synchronize()
    native = state()
    flag_gems.enable()
    torch.npu.synchronize()
    enabled = state()

    def compare(a, b):
        if not isinstance(a, dict) or not isinstance(b, dict) or "out" not in a or "out" not in b:
            return None
        flat = lambda t: [x for row in t for x in row] if isinstance(t[0], list) else list(t)
        return {k: max(abs(x - y) for x, y in zip(flat(a[k]), flat(b[k]))) for k in a}
    reference = _dense_reference(values_list, rhs_list)
    payload = {
        "kind": "flaggems-square-autograd-chain-break",
        "issue": 86, "records_only_no_verdict": True,
        "scope": "FlagGems 5.3.5 only (flag_gems.enable()); no candidate package involved",
        "environment": {
            "device": DEVICE, "model": str(torch.npu.get_device_name(0)),
            "torch": str(torch.__version__),
            "flag_gems": importlib.metadata.version("flag_gems"),
        },
        "csr_native": _csr_native_status(crow, col, values_list, rhs_list),
        "consumer_note": "The consumer reproduces the kit's spmm graph (square().mean() loss, "
                         "default full enable) on an index_add composition identical to the "
                         "candidate SpMM; the native CSR matmul status is recorded separately.",
        "native": native, "flag_gems_enable": enabled,
        "cpu_fp64_dense_reference": reference,
        "enabled_minus_native_max_abs": compare(enabled.get("spmm_consumer"), native.get("spmm_consumer")),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    for tag, block in (("native", native), ("flag_gems.enable()", enabled)):
        print(tag)
        for name, rec in block["grad_cases"].items():
            print(f"   {name:20s} {rec}")
        consumer = block["spmm_consumer"]
        print("   spmm consumer:", {k: (v if not isinstance(v, list) else '<list>') for k, v in consumer.items()})
    print("PROBE_JSON " + str(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
