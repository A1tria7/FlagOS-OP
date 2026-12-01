# spmm 输入收窄回归（评审 2026-11-30 第 1 点）。
#
# 说明: 稀疏布局张量在 dispatch 时携带稀疏专用键（SparseCsr*/Sparse*）,
# CPU 上无法经 torch.sparse.mm 拦截验证 guard——本文件直接单测生产
# impl（_sparse_mm_aten, 即注册到 dispatcher 的同一函数）的 guard 序列:
#   1) 非 CSR（COO）→ 后端键 redispatch 走原生（注册前可运行的调用
#      不因注册而破坏——评审 CPU 等价注册复现的"expects a CSR sparse
#      tensor"回归）;
#   2) CSR 混 dtype 显式报错（此前两侧各自查白名单, fp32 CSR 配 fp16
#      dense 被静默接受）;
#   3) CSR 正常输入在非 PPU 环境显式报错（不劫持、不静默）。
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops.spmm.kernel.thead_ppu import check_mm_inputs  # noqa: E402
from ops.spmm import register as spmm_register  # noqa: E402


def test_check_mm_inputs_layout_classification():
    torch.manual_seed(0)
    dense = torch.randn(8, 4)
    csr = torch.randn(6, 8).to_sparse_csr()
    coo = torch.randn(6, 8).to_sparse()
    assert check_mm_inputs(csr, dense) == "csr"
    assert check_mm_inputs(coo, dense) == "non_csr"


def test_check_mm_inputs_mixed_dtype_rejected():
    """评审实证: fp32 CSR 配 fp16 dense 此前被静默接受（各自查白名单）
    ——显式 dtype 比较后必须报错（两个方向）。"""
    csr32 = torch.randn(6, 8).to_sparse_csr()          # fp32
    dense16 = torch.randn(8, 4, dtype=torch.float16)   # fp16
    with pytest.raises(ValueError, match="same dtype"):
        check_mm_inputs(csr32, dense16)
    csr16 = torch.randn(6, 8).to(dtype=torch.float16).to_sparse_csr()
    dense32 = torch.randn(8, 4)
    with pytest.raises(ValueError, match="same dtype"):
        check_mm_inputs(csr16, dense32)


def test_coo_input_falls_through_to_native():
    """非 CSR（COO）输入经 guard redispatch 走原生, 结果与原生逐位一致
    （注册前可运行的 COO × dense 不因注册而破坏——评审复现回归）。"""
    torch.manual_seed(1)
    idx = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    vals = torch.randn(4)
    coo = torch.sparse_coo_tensor(idx, vals, (6, 8)).coalesce()
    dense = torch.randn(8, 4)
    ref = torch.sparse.mm(coo, dense)
    got = spmm_register._sparse_mm_aten(coo, dense)
    assert torch.equal(got, ref), "COO 输入必须走原生路径且结果一致"


def test_csr_mixed_dtype_rejected_at_guard():
    """CSR 混 dtype 在 guard 层显式报错（不进入实现、不静默）。"""
    csr32 = torch.randn(6, 8).to_sparse_csr()
    dense16 = torch.randn(8, 4, dtype=torch.float16)
    with pytest.raises(ValueError, match="same dtype"):
        spmm_register._sparse_mm_aten(csr32, dense16)


def test_csr_input_on_non_ppu_env_errors_explicitly():
    """CSR 正常输入在无 PPU 环境显式报错（绑定实现语义: 不劫持原生、
    不静默——错误信息含平台标识）。"""
    csr = torch.randn(6, 8).to_sparse_csr()
    dense = torch.randn(8, 4)
    with pytest.raises(RuntimeError, match="PPU"):
        spmm_register._sparse_mm_aten(csr, dense)


def test_coo_grad_path_falls_through_to_native():
    """COO 训练梯度路径同样走原生（Gowalla 链路的 dA/dB 语义不因注册
    改变）。"""
    torch.manual_seed(2)
    idx = torch.tensor([[0, 1, 2], [0, 1, 2]])
    # 原生参考: 独立叶子张量
    vals_ref = torch.randn(3, requires_grad=True)
    dense_ref = torch.randn(8, 4, requires_grad=True)
    coo_ref = torch.sparse_coo_tensor(idx, vals_ref, (6, 8)).coalesce()
    ref_out = torch.sparse.mm(coo_ref, dense_ref)
    ref_out.sum().backward()
    # guard 路径: 相同数据独立叶子
    vals = vals_ref.detach().clone().requires_grad_(True)
    dense = dense_ref.detach().clone().requires_grad_(True)
    coo = torch.sparse_coo_tensor(idx, vals, (6, 8)).coalesce()
    out = spmm_register._sparse_mm_aten(coo, dense)
    out.sum().backward()
    assert vals.grad is not None and dense.grad is not None
    assert torch.equal(vals.grad, vals_ref.grad)
    assert torch.equal(dense.grad, dense_ref.grad)


def test_counting_scope_csr_only():
    """计数语义（评审 2026-11-30 第二轮第 1 点）: 仅真正进入交付 CSR
    实现的调用计数——COO 原生回退不计数（训练验收单独统计交付实现
    命中; CPU 上验证计数作用域, PPU 上的执行口径见 PLATFORM）。"""
    torch.manual_seed(3)
    csr = torch.randn(6, 8).to_sparse_csr()
    coo = torch.randn(6, 8).to_sparse().coalesce()
    dense = torch.randn(8, 4)
    counter = {}
    # COO 回退: 不计数
    spmm_register._sparse_mm_aten(coo, dense, counter=counter)
    assert counter.get("n", 0) == 0, "COO 原生回退不得计入交付命中"
    # CSR 守卫通过: 计数（CPU 上随后因非 PPU 环境报错——计数作用域
    # 已在守卫通过点触发）
    with pytest.raises(RuntimeError, match="PPU"):
        spmm_register._sparse_mm_aten(csr, dense, counter=counter)
    assert counter.get("n", 0) == 1, "CSR 守卫通过必须计入交付命中"
    # 混 dtype 拒绝: 不计数
    dense16 = torch.randn(8, 4, dtype=torch.float16)
    with pytest.raises(ValueError, match="same dtype"):
        spmm_register._sparse_mm_aten(csr, dense16, counter=counter)
    assert counter.get("n", 0) == 1, "混 dtype 拒绝不得计数"
