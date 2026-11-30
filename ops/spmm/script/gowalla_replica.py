#!/usr/bin/env python3
"""Gowalla 形态训练步 replica: baseline / injected 双跑（issue #66 验收口径）。

背景: 公开的 FlagOpen/FlagScale 源里检索不到 Gowalla / LightGCN 训练入口,
目标容器也没有 FlagScale 与 Gowalla 数据（见 probes/p800_dense_sparse_report.md
§三）——真实训练入口需由台账方提供。本脚本按 LightGCN 的标准形态构造同构
训练步: CSR 归一化邻接 × 稠密特征（SpMM 消费位 ×2/前向）+ 反向（dB/d_vals
梯度位）, 形状/稀疏度/dtype 对齐 Gowalla（真机内存内缩样）, 固定图/权重/
输入/种子, 记录 loss 轨迹、步时、峰值显存。

两种模式（各为独立进程, docs/acceptance.md 口径）:
  baseline  显式 index_add 组合（台账记载的原训练回退路径, 不经注册）
  injected  A1 注册 ``aten::_sparse_mm`` 后, 模型走 ``torch.sparse.mm``

用法:
  python3 script/gowalla_replica.py --profile p800-kunlunxin --mode baseline --json-out reports/gowalla_replica_p800_baseline.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys_path = str(HERE)
if sys_path not in __import__("sys").path:
    __import__("sys").path.insert(0, sys_path)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, HERE / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default=None,
                    help="thead-ppu / p800-kunlunxin（缺省自动探测）")
    ap.add_argument("--mode", choices=["baseline", "injected"], required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--nodes", type=int, default=16384,
                    help="图节点数（Gowalla 70844 节点的内存内缩样）")
    ap.add_argument("--dim", type=int, default=64, help="嵌入维度")
    ap.add_argument("--density", type=float, default=0.0016,
                    help="边密度（对齐 Gowalla 平均度 ~107/节点 ÷ 节点数）")
    ap.add_argument("--chunk-elems", type=int, default=None,
                    help="SPMM_P800_CHUNK_ELEMS 覆盖（0 = 不分块; 对照用）")
    ap.add_argument("--device", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    from _profile import load_profile
    from kernel import platform as pf

    # 分块阈值覆盖（评审 2026-11-30 第 3 点: 对照分块/不分块须同图同种子
    # 独立进程）——必须在 ops.spmm.kernel 导入前设置（模块 import 时读取）
    if args.chunk_elems is not None:
        os.environ["SPMM_P800_CHUNK_ELEMS"] = str(args.chunk_elems)
    chunk_elems = int(os.environ.get("SPMM_P800_CHUNK_ELEMS", 1 << 26))

    profile = load_profile(args.profile)
    backend = pf.get_backend(profile.name)
    dev = torch.device(args.device or profile.torch_device)
    torch.cuda.set_device(dev)
    torch.cuda.empty_cache()

    # ── 固定图（行归一化邻接, LightGCN 预处理形态）与固定初始嵌入 ──
    g = torch.Generator().manual_seed(20261125)
    m = args.nodes
    dense = (torch.rand(m, m, generator=g) < args.density).float().to(dev)
    deg = dense.sum(1, keepdim=True).clamp_min(1.0)
    adj = (dense / deg).to_sparse_csr()
    nnz = int(adj.values().shape[0])
    # 构图完成后才重置峰值（评审 2026-11-30 第 3 点: 先前在构图前重置,
    # 2053 MiB 记录混入 16384² 稠密构图开销）
    del dense, deg
    pf.synchronize(str(dev))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    torch.manual_seed(20261125)
    emb = (torch.randn(m, args.dim, device=dev) * 0.1).requires_grad_(True)
    w = (torch.randn(args.dim, args.dim, device=dev) * 0.1).requires_grad_(True)
    opt = torch.optim.SGD([emb, w], lr=0.1)

    def index_add_spmm(csr, rhs):
        crow = csr.crow_indices().long()
        rows = torch.repeat_interleave(
            torch.arange(csr.shape[0], device=crow.device), crow[1:] - crow[:-1])
        col = csr.col_indices()
        val = csr.values()
        out = torch.zeros(csr.shape[0], rhs.shape[1], dtype=torch.float32,
                          device=rhs.device)
        out.index_add_(0, rows,
                       val.float().unsqueeze(1) * rhs.float().index_select(0, col))
        return out.to(rhs.dtype)

    def fwd(adj, x):
        if args.mode == "injected":
            h = torch.sparse.mm(adj, x)
            h2 = torch.sparse.mm(adj, h)
        else:
            h = index_add_spmm(adj, x)
            h2 = index_add_spmm(adj, h)
        return h2 @ w

    def step(i):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = fwd(adj, emb)
        # BPR 风格代理损失: 正样本对内积 + L2（收敛性只作轨迹对照, 不作精度声明）
        pos = (out * out.roll(1, 0)).sum(-1).mean()
        loss = -pos + out.float().pow(2).mean() * 0.01
        loss.backward()
        opt.step()
        pf.synchronize(str(dev))
        return float(loss.detach()), time.perf_counter() - t0

    # ── 注入模式: 注册在首个前向之前（消费位全部命中）──
    if args.mode == "injected":
        from register import register_a1
        counter = {"n": 0}
        register_a1(profile.dispatch_key, counter=counter)

    steps = []
    for i in range(args.steps):
        loss, dt = step(i)
        steps.append({"step": i, "loss": loss, "step_s": round(dt, 4)})
    peak = int(torch.cuda.max_memory_allocated(dev))
    # 前向消费位 = steps × 2（两层传播）; injected 的 counter 即 aten 命中数
    total_spmm = counter["n"] if args.mode == "injected" else args.steps * 2

    result = {
        "op": "spmm", "mode": args.mode, "profile": profile.name,
        "device": str(dev), "device_name": torch.cuda.get_device_name(dev),
        "nodes": m, "dim": args.dim, "density": args.density, "nnz": nnz,
        "chunk_elems": chunk_elems,
        "chunks": (1 if chunk_elems == 0
                   else max(1, -(-nnz * args.dim // chunk_elems))),
        "steps": args.steps, "total_spmm_calls": total_spmm,
        "loss_first": steps[0]["loss"], "loss_last": steps[-1]["loss"],
        "losses": [s["loss"] for s in steps],
        "mean_step_s": round(sum(s["step_s"] for s in steps) / len(steps), 4),
        "step_times_s": [s["step_s"] for s in steps],
        "peak_memory_bytes": peak,
        "peak_memory_MiB": round(peak / 2**20, 1),
        "native_used": args.mode == "baseline" and profile.name != "p800-kunlunxin",
        "baseline_impl": ("native torch.sparse.mm" if (args.mode == "baseline" and profile.name != "p800-kunlunxin")
                          else "index_add 组合（台账记载的原训练回退路径）"),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print("saved ->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
