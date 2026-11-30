# P800 直调实现的张量形状契约回归（审阅 2026-12-03 第 3 点）。
#
# 曾回归: `_softmax_p800_direct_out` / `native_layer_norm_p800_direct_out`
# 在预分配 out 形状不符时直接 copy_ 报尺寸错（原生 .out 语义是自动调整）;
# `LN_P800_STABLE` 统计量的 reshape(flat,1) 在 3D 输入下破坏 keepdim
# 契约（(2,3,1) → (6,1)）。
#
# 本回归需真实设备张量（p800 直调含设备校验）——无设备栈跳过。
from __future__ import annotations

import importlib

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="需真实设备（p800 直调设备校验）")


def test_softmax_direct_out_resizes_preallocated_empty():
    """(2,3) 输入 + torch.empty(0) 输出 → 自动调整后正确写出（原生语义）。"""
    kernel = importlib.import_module("ops._softmax.kernel.p800_kunlunxin")
    x = torch.randn(2, 3, device="cuda", dtype=torch.float16)
    out = torch.empty(0, device="cuda", dtype=torch.float16)
    kernel._softmax_p800_direct_out(x, -1, False, out)
    assert out.shape == (2, 3)
    ref = torch.ops.aten._softmax.default(x, -1, False)
    assert torch.equal(out, ref)


def test_native_layer_norm_direct_out_resizes_preallocated_empty():
    """(2,3) 输入 + empty(0) 三个输出 → 自动调整后正确写出。"""
    kernel = importlib.import_module(
        "ops.native_layer_norm.kernel.p800_kunlunxin")
    x = torch.randn(2, 3, device="cuda", dtype=torch.float16)
    w = torch.randn(3, device="cuda", dtype=torch.float16)
    b = torch.randn(3, device="cuda", dtype=torch.float16)
    out0 = torch.empty(0, device="cuda", dtype=torch.float16)
    out1 = torch.empty(0, device="cuda")
    out2 = torch.empty(0, device="cuda")
    r = kernel.native_layer_norm_p800_direct_out(
        x, [3], w, b, 1e-5, out0, out1, out2)
    assert out0.shape == (2, 3) and out1.shape == (2, 1) and out2.shape == (2, 1)
    ref = torch.ops.aten.native_layer_norm.default(x, [3], w, b, 1e-5)
    assert torch.equal(out0, ref[0]) and torch.equal(out1, ref[1]) \
        and torch.equal(out2, ref[2])
    _ = r


def test_ln_p800_stable_keepdim_3d_input():
    """LN_P800_STABLE: 3D 输入末维归一 → mean/rstd keepdim (2,3,1) 非 (6,1)。"""
    kernel = importlib.import_module(
        "ops.native_layer_norm.kernel.p800_kunlunxin")
    x = torch.randn(2, 3, 4, device="cuda", dtype=torch.float16)
    w = torch.randn(4, device="cuda", dtype=torch.float16)
    b = torch.randn(4, device="cuda", dtype=torch.float16)
    out, mean, rstd = kernel._stable(x, [4], w, b, 1e-5)
    assert mean.shape == (2, 3, 1), f"mean 形状 {tuple(mean.shape)}"
    assert rstd.shape == (2, 3, 1), f"rstd 形状 {tuple(rstd.shape)}"
    assert mean.dtype == torch.float32 and rstd.dtype == torch.float32
    # 数值对照原生（fp32 域, keepdim 语义）
    ref = torch.ops.aten.native_layer_norm.default(
        x.float(), [4], w.float(), b.float(), 1e-5)
    assert (mean - ref[1].float()).abs().max().item() < 1e-5
    assert (rstd - ref[2].float()).abs().max().item() < 1e-5
