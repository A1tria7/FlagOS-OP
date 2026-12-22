# 应用层验证: GNN 特征传播 consumer（SpMM 消费位）双跑。
#
# Gowalla 训练链路的 SpMM 消费形态 = 图卷积特征传播 H' = Â @ H（issue
# #57/#66: Torch-FL + FlagScale Gowalla 训练使用 CSR 稀疏×稠密）——本
# consumer 用 2 层传播复现该消费位（真机内存内缩样 4k 节点）。
#
# 基线口径按平台分化（都有独立进程隔离, docs/testing.md「每用例独立子进程」）:
#   - thead-ppu:      原生 ``torch.sparse.mm`` 可用（cusparse 暖进程路径）→
#                     基线 = 原生; 注入 = A1 注册后的组合实现。
#   - p800-kunlunxin: 原生 CSR SpMM **不可用**（cusparseCreate 失败, 见
#                     probes/p800_dense_sparse_report.md §三）→ 基线改为台账
#                     记载的原训练回退路径 = index_add 组合（显式实现, 不经
#                     注册）; 注入 = 同模型走 ``torch.sparse.mm`` + A1 注册。
#                     两条路径数学等价（同 fp32 累加域, 分组不同 → 容差断言）。
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
ROOT = OP_DIR.parent.parent
sys.path.insert(0, str(OP_DIR))
sys.path.insert(0, str(ROOT))

_CALLS = {"n": 0}

# Gowalla（LightGCN 预处理形态）的真机缩样: 70844 节点 / 107 万交互的
# 同构小图 4096 节点, 特征宽 32（Gowalla 论文设置: 64/128, 缩样用 32）
GRAPH = {"m": 4096, "k": 32, "density": 0.01, "seed": 20261125}


def _build_adj(dev, m, density, seed):
    import torch
    g = torch.Generator().manual_seed(seed)  # CPU 生成后搬运（跨设备可复现）
    dense = (torch.rand(m, m, generator=g) < density).float().to(dev)
    # 行归一化邻接（Gowalla GCN 预处理形态）
    deg = dense.sum(1, keepdim=True).clamp_min(1.0)
    adj = dense / deg
    return adj.to_sparse_csr(), dense


def _index_add_spmm(csr, rhs):
    """index_add 组合（原训练回退路径, fp32 累加）——p800 的基线。"""
    import torch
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


def _build_model(dev, dim, spmm_fn):
    import torch

    class TwoLayerGCN:
        """2 层图卷积: H1 = σ(Â H0 W1), H2 = Â H1 W2（SpMM 消费位 ×2）。"""

        def __init__(self):
            torch.manual_seed(20261125)
            self.spmm_fn = spmm_fn
            self.w1 = (torch.randn(dim, dim, device=dev) * 0.1
                       ).requires_grad_(True)
            self.w2 = (torch.randn(dim, dim, device=dev) * 0.1
                       ).requires_grad_(True)

        def __call__(self, adj, x):
            h = torch.nn.functional.relu(spmm_fn(adj, x) @ self.w1)
            return spmm_fn(adj, h) @ self.w2

    return TwoLayerGCN()


def _run_mode(profile, mode):
    import torch

    from register import register_a1

    dev = profile.torch_device
    adj, dense = _build_adj(dev, GRAPH["m"], GRAPH["density"], GRAPH["seed"])
    generator = torch.Generator(device="cpu").manual_seed(19)
    x = torch.randn(GRAPH["m"], GRAPH["k"], generator=generator).to(dev)

    native_ok = profile.name not in ("p800-kunlunxin", "ascend910")
    if mode == "baseline":
        if native_ok:
            model = _build_model(dev, GRAPH["k"], torch.sparse.mm)
        else:
            model = _build_model(dev, GRAPH["k"], _index_add_spmm)
    else:  # injected: A1 注册 torch.sparse.mm 路径
        _CALLS["n"] = 0
        lib = register_a1(profile.dispatch_key, counter=_CALLS)
        assert lib is not None
        model = _build_model(dev, GRAPH["k"], torch.sparse.mm)

    with torch.no_grad():
        output = model(adj, x).detach().cpu()
        propagation = model(adj, x).detach()
        for _ in range(2):
            propagation = model(adj, propagation).detach()
        propagation = propagation.cpu()

    model = _build_model(dev, GRAPH["k"], model.spmm_fn)
    out = model(adj, x)
    loss = out.float().pow(2).mean()
    loss.backward()
    grads = [model.w1.grad, model.w2.grad]
    grad_finite = [bool(g is not None and torch.isfinite(g).all()) for g in grads]
    assert all(grad_finite), f"{mode} gradients are missing or non-finite"
    calls = _CALLS["n"] if mode == "injected" else 0
    if mode == "injected":
        assert calls >= 8, f"injected SpMM calls={calls} < 8"

    output_path = Path(tempfile.gettempdir()) / (
        f"spmm-{mode}-{id(profile)}-output.pt")
    grads_path = Path(tempfile.gettempdir()) / (
        f"spmm-{mode}-{id(profile)}-grads.pt")
    torch.save({"model": output, "propagation": propagation}, output_path)
    torch.save(grads, grads_path)
    return {
        "mode": mode,
        "registered": mode == "injected",
        "native_used": native_ok and mode == "baseline",
        "calls": calls,
        "output_path": str(output_path),
        "grads_path": str(grads_path),
    }


def _worker_env(profile):
    """子进程沿用父进程选定的设备（issue #88）。

    子进程只按 profile 名重解析设备，``_profile.py`` 对 p800 给出的是硬编码
    默认 ``cuda:1``；交接包 ``run.py source --device 0`` 只改写父进程的
    profile。单卡可见时 ``cuda:1`` 不存在，baseline 子进程直接非零退出。
    显式透传 ``torch_device``；独立运行时它本来就取自同一环境变量，行为不变。
    """
    return {**os.environ, "SPMM_TEST_DEVICE": str(profile.torch_device)}


def _run_worker(profile, mode):
    command = [sys.executable, str(Path(__file__).resolve()),
               profile.name, mode]
    result = subprocess.run(
        command, check=True, capture_output=True, text=True,
        env=_worker_env(profile))
    return json.loads(result.stdout.splitlines()[-1])


def run(profile):
    import torch

    try:
        baseline = _run_worker(profile, "baseline")
        injected = _run_worker(profile, "injected")
        assert injected["calls"] >= 8, \
            f"injected SpMM calls={injected['calls']} < 8"
        # 两平台统一口径（评审 2026-11-30 第 1 点）: baseline 进程不含
        # A1 注册且零注入命中; injected 实际 CSR 命中 ≥ 8
        assert baseline["registered"] is False, \
            "baseline process must not contain the A1 registration"
        assert baseline["calls"] == 0, \
            f"baseline 零注入命中要求: calls={baseline['calls']}"
        assert injected["registered"] is True, \
            "injected process must contain the A1 registration"

        base_out = torch.load(baseline["output_path"])
        inj_out = torch.load(injected["output_path"])
        base_grads = torch.load(baseline["grads_path"])
        inj_grads = torch.load(injected["grads_path"])
        model_diff = (inj_out["model"].float() - base_out["model"].float()).abs().max().item()
        prop_diff = (inj_out["propagation"].float() - base_out["propagation"].float()).abs().max().item()
        diff = max(model_diff, prop_diff)
        # 实现替换型算子: 累加序不同 → 容差断言不追位级（docs/testing.md 断言策略）
        assert diff < 1e-5, f"GCN output diff={diff}"
        grad_diffs = [(inj - base).abs().max().item()
                      for inj, base in zip(inj_grads, base_grads)]
        assert max(grad_diffs) < 1e-4, f"training gradient diff={grad_diffs}"
        assert all(torch.isfinite(grad).all()
                   for grad in base_grads + inj_grads), \
            "training gradients must be finite"

        return {"ok": True,
                "consumer": "2-layer GCN feature propagation (fp32, 4k nodes)",
                "out_diff": model_diff,
                "propagation_diff": prop_diff,
                "grad_diff": grad_diffs,
                "baseline_calls": baseline["calls"],
                "injected_calls": injected["calls"],
                "spmm_calls": injected["calls"]}
    finally:
        for worker in (baseline if "baseline" in locals() else None,
                       injected if "injected" in locals() else None):
            if worker is None:
                continue
            for key in ("output_path", "grads_path"):
                Path(worker[key]).unlink(missing_ok=True)


if __name__ == "__main__":
    from _profile import load_profile
    profile_name = sys.argv[1] if len(sys.argv) > 1 else "thead-ppu"
    if len(sys.argv) > 2 and sys.argv[2] in ("baseline", "injected"):
        print(json.dumps(_run_mode(load_profile(profile_name), sys.argv[2])))
    else:
        print(run(load_profile(profile_name)))
