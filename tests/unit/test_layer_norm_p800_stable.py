# 公共 layer_norm kernel 稳定路径回归（审阅 2026-12-05 第 3 点）。
#
# 曾回归: `layer_norm_stats` 稳定路径返回 `_stable(...)[1:]`（丢 output）
# → 注册入口 `_LayerNormFn.forward` 解包 "expected 3, got 2"; `_stable`
# 的 mean/rstd `reshape(flat,1)` 在 3D 输入下破坏 keepdim 契约
# （(2,3,1)→(6,1)）。修复后与 native_layer_norm 统一:
# output、keepdim mean、keepdim rstd 三元组。
#
# 覆盖: 注册入口前向（autograd Function 经 _LayerNormFn）+ 反向
# （kernel 的 backward 以 stub 断言被调用——CPU 上无法 redispatch）。
# 设备校验以 stub 绕过（审阅复现形态: 仅替换设备校验并选中 P800 后端）。
from __future__ import annotations

import importlib
import os

import pytest
import torch

LN_P800 = "ops.layer_norm.kernel.p800_kunlunxin"
INPUT_SHAPES = [(2, 4), (2, 3, 4)]        # 2D（历史口径）+ 3D（keepdim 回归）


@pytest.fixture
def ln_kernel(monkeypatch):
    kernel = importlib.import_module(LN_P800)
    monkeypatch.setattr(kernel, "_validate", lambda *a, **k: None)
    monkeypatch.setenv("LN_P800_STABLE", "1")
    return kernel


@pytest.mark.parametrize("shape", INPUT_SHAPES)
def test_layer_norm_stats_returns_full_triple(ln_kernel, shape):
    """stats 稳定路径必须返回 (out, keepdim mean, keepdim rstd) 三元组。"""
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=torch.float32)
    w = torch.randn(shape[-1])
    b = torch.randn(shape[-1])
    out, mean, rstd = ln_kernel.layer_norm_stats(x, [shape[-1]], w, b, 1e-5)
    keep = shape[:-1] + (1,)
    assert out.shape == shape
    assert mean.shape == keep, f"mean 形状 {tuple(mean.shape)} != {keep}"
    assert rstd.shape == keep, f"rstd 形状 {tuple(rstd.shape)} != {keep}"
    assert mean.dtype == torch.float32 and rstd.dtype == torch.float32
    # 数值对照原生（fp32 域）
    ref = torch.ops.aten.native_layer_norm.default(x, [shape[-1]], w, b, 1e-5)
    assert (out - ref[0]).abs().max().item() < 1e-5
    assert (mean - ref[1]).abs().max().item() < 1e-5
    assert (rstd - ref[2]).abs().max().item() < 1e-5


@pytest.mark.parametrize("shape", INPUT_SHAPES)
def test_registration_entry_forward_backward(ln_kernel, monkeypatch, shape):
    """注册入口（autograd Function）前向 + 反向: 3 元组解包不再失败,
    backward 调用 kernel 的 backward（stub 断言被调用——CPU 无法
    redispatch 厂商 kernel）。"""
    reg = importlib.import_module("ops.layer_norm.register")
    p800k = importlib.import_module(LN_P800)

    bwd_calls = {"n": 0}

    def fake_backward(grad_out, input, normalized_shape, mean, rstd,
                      weight, bias, masks):
        bwd_calls["n"] += 1
        gi = torch.ones_like(input)
        gw = torch.ones_like(weight) if weight is not None else None
        gb = torch.ones_like(bias) if bias is not None else None
        return gi, gw, gb

    monkeypatch.setattr(p800k, "layer_norm_backward", fake_backward)
    # 注册入口（与审阅复现同路径）: register_a1 绑定 p800 kernel →
    # layer_norm_aten 直调入口（_LayerNormFn.apply → kernel.stats 三元组
    # → backward → kernel.layer_norm_backward）
    reg = importlib.import_module("ops.layer_norm.register")
    saved = (reg._probe_ok, reg._LIB, reg._KERNEL, reg._PLATFORM)
    lib = None
    try:
        reg._probe_ok = lambda backend: True
        lib = reg.register_a1("AutogradCUDA", platform="p800-kunlunxin")
        torch.manual_seed(0)
        x = torch.randn(*shape, dtype=torch.float32, requires_grad=True)
        w = torch.randn(shape[-1], dtype=torch.float32, requires_grad=True)
        b = torch.randn(shape[-1], dtype=torch.float32, requires_grad=True)
        out = reg.layer_norm_aten(x, [shape[-1]], w, b, 1e-5)
        assert out.shape == shape
        out.sum().backward()
        assert bwd_calls["n"] == 1, "注册入口 backward 未调用 kernel"
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert w.grad is not None and b.grad is not None
    finally:
        # 释放注册（Library 回收即注销, 避免污染同进程其他用例）
        reg._LIB, reg._KERNEL, reg._PLATFORM = None, None, None
        reg._probe_ok = saved[0]
        del lib
        _ = saved[1:]
