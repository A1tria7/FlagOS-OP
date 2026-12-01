#!/usr/bin/env python3
"""LightGCN Gowalla 接入预演（评审 2026-11-30/12-01 建议: 等待训练环境时,
用公开参考实现的真实图做 CSR 接入预演, 记录布局/nnz/索引与值 dtype）。

数据: gusye1234/LightGCN-PyTorch @947ca2b data/gowalla/（s_pre_adj_mat.npz
= 训练实际加载的 D^-1/2·A·D^-1/2 归一化邻接; 与 dataloader.py 现算路径
一致）。调用链（公开参考实现）:
  dataloader.py `getSparseGraph()` → COO 图（torch.sparse.FloatTensor）
  model.py `computer()` → `torch.sparse.mm(g_droped, all_emb)`（两处/层）
即**训练原生形态为 COO**; 本预演将其合并去重后的图转成 CSR 做接入验证。

用法（独立进程; 原生 CSR 路径有冷启动 abort 风险——隔离取证口径）:
  python3 gowalla_rehearsal.py --mode native   [--dtype fp32]
  python3 gowalla_rehearsal.py --mode injected [--dtype fp32] [--register]
  python3 gowalla_rehearsal.py --mode coo      [--dtype fp32]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def load_csr():
    """加载训练用的归一化邻接（scipy CSR → torch CSR）。"""
    import scipy.sparse as sp
    norm = sp.load_npz(HERE / "s_pre_adj_mat.npz")   # 已合并重复项
    csr = torch.sparse_csr_tensor(
        torch.from_numpy(norm.indptr.astype(np.int64)),
        torch.from_numpy(norm.indices.astype(np.int64)),
        torch.from_numpy(norm.data.astype(np.float32)),
        torch.Size(norm.shape))
    return csr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["native", "injected", "coo"],
                    required=True)
    ap.add_argument("--dtype", default="fp32",
                    choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--device", default=os.environ.get(
        "SPMM_TEST_DEVICE", "cuda:0"))
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES",
                          args.device.split(":")[-1])
    dev = torch.device("cuda:0")

    csr = load_csr().to(dev)
    dt = {"fp32": torch.float32, "fp16": torch.float16,
          "bf16": torch.bfloat16}[args.dtype]
    csr = torch.sparse_csr_tensor(
        csr.crow_indices(), csr.col_indices(),
        csr.values().to(dt), csr.shape)
    torch.manual_seed(20261130)
    emb = torch.randn(csr.shape[1], 64, dtype=dt, device=dev)

    meta = {
        "layout": "csr", "shape": list(csr.shape),
        "nnz": int(csr.values().numel()),
        "crow_dtype": str(csr.crow_indices().dtype),
        "col_dtype": str(csr.col_indices().dtype),
        "values_dtype": str(csr.values().dtype),
        "dense_dtype": dt and str(dt), "dense_shape": list(emb.shape),
        "source": "gusye1234/LightGCN-PyTorch@947ca2b data/gowalla/"
                  "s_pre_adj_mat.npz（训练实际加载的归一化邻接）",
    }
    result = {"meta": meta, "mode": args.mode}

    if args.mode == "native":
        got = torch.sparse.mm(csr, emb)
        result["ok"] = True
        result["out_shape"] = list(got.shape)
        result["sample"] = got[:2, :4].float().tolist()
    elif args.mode == "coo":
        # 训练原生形态: COO（torch.sparse.FloatTensor 构造）
        coo = csr.to_sparse().coalesce()
        got = torch.sparse.mm(coo, emb)
        result["ok"] = True
        result["out_shape"] = list(got.shape)
        result["sample"] = got[:2, :4].float().tolist()
    else:  # injected
        sys.path.insert(0, str(HERE.parents[2]))
        import importlib
        reg = importlib.import_module("ops.spmm.register")
        reg.register_a1("AutogradCUDA", platform="thead-ppu")
        got = torch.sparse.mm(csr, emb)
        result["ok"] = True
        result["out_shape"] = list(got.shape)
        result["sample"] = got[:2, :4].float().tolist()
        result["delivery_hits"] = "见 A1_SPMM_COUNT_FILE 计数文件"

    out = HERE / f"rehearsal_{args.mode}_{args.dtype}.json"
    out.write_text(json.dumps(result, indent=1))
    print("OK ->", out.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
