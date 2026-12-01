#!/usr/bin/env python3
"""最小可复现训练闭环（评审 2026-12-01 第四轮口径）。

两项对照:

A) **单次参数更新同起点对照**（判定性）:
   一份 W0 权重, baseline（index_add 参考直调, 未注册）与 injected
   （A1 注册 dispatch → spmm_ppu）各从同一起点做一次
   forward → loss → backward → optimizer.step(); 对照 loss、
   dW = W_after - W0、梯度的 max abs err / rel err / NaN-Inf。
   判据: dW 相对误差 < GEMM 档 5e-2（docs/acceptance.md; 同一实现
   差异预期为 index_add 原子加 ~1e-7 噪声), 超限计入失败。

B) **稳态性能**（非判定, 按实测报告）: warmup 3 步 → 设备同步 →
   reset_peak_memory_stats → 20 个完整训练步（每步同步计时）→
   均值单步耗时 + 峰值显存。baseline（原生 COO, 未注册）与
   injected（CSR 交付, 注册 + 交付计数断言 ≥ 步数）分别测量。

JSON 报告: shape/nnz/feature/dtype/索引 dtype/seed/commit/环境/命令
+ A/B 全部结果。完整 Gowalla（LightGCN）训练归 #70 后续消费方集成。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
GEMM_TOL = 5e-2          # docs/acceptance.md GEMM/乘加放大档 rel 5e-2


def index_add_reference(csr, dense):
    """参考/回退实现: index_add 组合（kernel.spmm_ppu 同式; 未注册直调）。"""
    crow = csr.crow_indices()
    col = csr.col_indices()
    val = csr.values()
    m = csr.shape[0]
    rows = torch.repeat_interleave(
        torch.arange(m, device=val.device), crow[1:] - crow[:-1])
    out = torch.zeros(m, dense.shape[1], dtype=torch.float32,
                      device=val.device)
    out.index_add_(0, rows,
                   val.float().unsqueeze(1) * dense.float().index_select(0, col))
    return out.to(val.dtype)


def build_small_csr(n, m, density, seed, dev):
    import numpy as np
    rng = np.random.RandomState(seed)
    rows = rng.randint(0, n, size=int(n * m * density))
    cols = rng.randint(0, m, size=int(n * m * density))
    vals = rng.randn(len(rows)).astype(np.float32)
    order = np.lexsort((cols, rows))
    crow = np.zeros(n + 1, dtype=np.int64)
    np.add.at(crow, rows[order] + 1, 1)
    crow = np.cumsum(crow)
    csr = torch.sparse_csr_tensor(
        torch.from_numpy(crow), torch.from_numpy(cols[order].copy()),
        torch.from_numpy(vals), (n, m)).to(dev)
    return csr


def one_update(mode: str, W0: torch.Tensor, csr, target, dev, *,
               counter=None):
    """同起点单次参数更新: 复制 W0 → forward/loss/backward/step。

    baseline: index_add 参考直调（未注册）; injected: 注册 dispatch
    （aten::_sparse_mm → spmm_ppu; counter 在成功返回后由 register 层
    计数——见 ops/spmm/register.py）。
    """
    m, f = W0.shape
    E = torch.nn.Embedding(m, f).to(dev)
    with torch.no_grad():
        E.weight.copy_(W0)
    opt = torch.optim.Adam(E.parameters(), lr=1e-3)
    if mode == "baseline":
        out = index_add_reference(csr, E.weight)
    else:
        out = torch.sparse.mm(csr, E.weight)   # injected: A1 注册 dispatch
    loss = ((out - target) ** 2).mean()
    loss.backward()
    opt.step()
    return {
        "loss": float(loss.detach()),
        "W_after": E.weight.detach().cpu(),
        "dW": (E.weight.detach().cpu() - W0.cpu()),
        "grad": E.weight.grad.detach().cpu()
        if E.weight.grad is not None else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=os.environ.get(
        "SPMM_TEST_DEVICE", "cuda:0"))
    ap.add_argument("--steps", type=int, default=20,
                    help="稳态性能计时步数（B 项）")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--m", type=int, default=512)
    ap.add_argument("--feature", type=int, default=64)
    ap.add_argument("--out", default=str(HERE / "train_closure_report.json"))
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES",
                          args.device.split(":")[-1])
    dev = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                capture_output=True, text=True,
                                timeout=10).stdout.strip()
    except Exception:
        commit = "unknown"

    csr = build_small_csr(args.n, args.m, 0.02, args.seed, dev)
    target = torch.randn(args.n, args.feature, device=dev)
    W0 = torch.randn(args.m, args.feature, device=dev)

    # ── A) 单次参数更新同起点对照（baseline 先行/未注册, 随后注册注入） ──
    res_base = one_update("baseline", W0, csr, target, dev)
    reg = None
    counter = {}
    sys.path.insert(0, str(REPO_ROOT))
    import importlib
    reg = importlib.import_module("ops.spmm.register")
    reg.register_a1("AutogradCUDA", counter=counter, platform="thead-ppu")
    res_inj = one_update("injected", W0, csr, target, dev)
    inj_count_single = counter.get("n", 0)

    loss_err = abs(res_base["loss"] - res_inj["loss"])
    loss_rel = loss_err / max(abs(res_base["loss"]), 1e-12)
    dW_err = (res_inj["dW"] - res_base["dW"]).abs().max().item()
    dW_scale = res_base["dW"].abs().max().item()
    dW_rel = dW_err / max(dW_scale, 1e-12)
    grad_err = ((res_inj["grad"] - res_base["grad"]).abs().max().item()
                if res_base["grad"] is not None and
                res_inj["grad"] is not None else None)
    grad_rel = (grad_err / max(res_base["grad"].abs().max().item(), 1e-12)
                if grad_err is not None else None)
    nan_inf = {
        "loss_finite": bool(np.isfinite(res_base["loss"])
                            and np.isfinite(res_inj["loss"])),
        "dW_finite": bool(np.isfinite(res_base["dW"]).all()
                          and np.isfinite(res_inj["dW"]).all()),
        "grad_finite": bool(grad_err is None or
                            (np.isfinite(res_base["grad"]).all()
                             and np.isfinite(res_inj["grad"]).all())),
    }
    # 判据: dW 相对误差 < GEMM 档 5e-2（同实现差异预期 ~1e-7 原子加噪声;
    # 超限计入失败——评审 2026-12-01 第 1 点: 保存 loss 与 W_after-W0
    # 误差, 写明容差, 超限计入失败）
    update_ok = (dW_rel < GEMM_TOL and loss_rel < GEMM_TOL
                 and all(nan_inf.values()))

    # ── B) 稳态性能（warmup → 同步 → reset 峰值 → 计时步） ──
    def timing(mode: str, counter_t: dict) -> dict:
        # injected 模式要求已注册（main 中注册一次, 全程复用）
        E = torch.nn.Embedding(args.m, args.feature).to(dev)
        with torch.no_grad():
            E.weight.copy_(W0)
        opt = torch.optim.Adam(E.parameters(), lr=1e-3)

        def full_step():
            if mode == "baseline":
                out = index_add_reference(csr, E.weight)
            else:
                out = torch.sparse.mm(csr, E.weight)
            loss = ((out - target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        for _ in range(args.warmup):
            full_step()
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)     # 预热结束、同步后重置
        times = []
        for _ in range(args.steps):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            full_step()
            torch.cuda.synchronize(dev)
            times.append(round((time.perf_counter() - t0) * 1000, 3))
        peak = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
        return {
            "mode": mode,
            "warmup": args.warmup,
            "steps": args.steps,
            "step_ms": times,
            "step_ms_mean": round(sum(times) / len(times), 3),
            "peak_mb": round(peak, 2),
            "delivery_counter_n": int(counter_t.get("n", 0)),
        }

    time_base = timing("baseline", counter_t={})
    time_inj = timing("injected", counter_t=counter)
    # 注入计时段落断言: baseline 不命中（未注册 → 计数 0）、
    # injected 命中 ≥ 计时步数（评审 2026-12-01 第 2 点）
    assert time_base["delivery_counter_n"] == 0, "baseline 不得命中交付计数"
    assert time_inj["delivery_counter_n"] >= args.steps, \
        f"injected 交付命中不足: {time_inj['delivery_counter_n']}"

    slowdown = round(
        time_inj["step_ms_mean"] / max(time_base["step_ms_mean"], 1e-9), 3)

    report = {
        "meta": {
            "csr_shape": [args.n, args.m],
            "nnz": int(csr.values().numel()),
            "feature_width": args.feature,
            "values_dtype": str(csr.values().dtype),
            "index_dtype": str(csr.crow_indices().dtype),
            "seed": args.seed,
            "commit": commit,
            "device": torch.cuda.get_device_name(dev),
            "torch": torch.__version__,
            "collected_at": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "command": f"python3 minimal_train_closure.py --device {args.device}"
                       f" --steps {args.steps} --warmup {args.warmup} "
                       f"--seed {args.seed}",
        },
        "A_单次参数更新同起点对照": {
            "loss_baseline": res_base["loss"],
            "loss_injected": res_inj["loss"],
            "loss_abs_err": loss_err,
            "loss_rel_err": loss_rel,
            "dW_max_abs_err": dW_err,
            "dW_max_abs_ref_scale": dW_scale,
            "dW_rel_err": dW_rel,
            "grad_max_abs_err": grad_err,
            "grad_rel_err": grad_rel,
            "tolerance": f"GEMM 档 rel {GEMM_TOL}",
            "update_ok": update_ok,
            "nan_inf": nan_inf,
        },
        "B_稳态性能": {
            "baseline": time_base,
            "injected": time_inj,
            "slowdown_x": slowdown,
            "note": "按实测报告（注入约慢 "
                    f"{round((slowdown - 1) * 100)}%）; 计数断言: baseline "
                    "交付计数=0（未注册）, injected ≥ 计时步数",
        },
        "status": "PASS" if (update_ok) else "FAIL",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }
    Path(args.out).write_text(
        json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(f"A: update_ok={update_ok} dW_rel={dW_rel:.3e} "
          f"loss_rel={loss_rel:.3e} | B: base={time_base['step_ms_mean']}ms "
          f"inj={time_inj['step_ms_mean']}ms (x{slowdown}) | "
          f"hits: base=0 inj={time_inj['delivery_counter_n']} "
          f"-> {report['status']} -> {args.out}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
