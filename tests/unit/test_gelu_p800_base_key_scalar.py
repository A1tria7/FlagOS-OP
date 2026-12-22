# GELU 基键分支的标量/空张量回归（审阅 2026-12-05 第 4 点）。
#
# 曾回归: 基键分支用 `self.dim() == 0` 判空——0 维标量 `tensor(1.)` 有
# 一个元素却被当作空张量, 前向返回未写入的 empty_like（1.0 → ~0 而非
# 0.841345）; 反向对空/标量返回二元组（ATen gelu_backward 契约为单个
# Tensor）。修复后: numel-only 空判定 + 标量 reshape 参与计算 +
# 反向单 Tensor 契约。
#
# 本回归（CPU, stub 设备校验/上下文/launch——数值由 CPU 解析公式产出,
# 验证「标量参与计算/返回类型/形状」; Triton 数值本体由真机 example
# 覆盖）。
from __future__ import annotations

import contextlib
import importlib
import math

import pytest
import torch

P800 = "ops.gelu.kernel.p800_kunlunxin"


def _import_p800_kernel():
    """导入 P800 gelu kernel; 无 triton 环境（CI CPU）注入最小 triton
    stub 后重导（审阅 2026-12-10 第 2 点: 隔离导入依赖, 让标量/空张量
    回归在通用 CPU CI 运行——测试替换 _launch, Triton 数值本体不在
    CPU 路径执行）。stub 生命周期: 仅本次导入注入, 不清理（CI 全程
    无真 triton, 无副作用）。"""
    import sys
    import types
    try:
        return importlib.import_module(P800)
    except ModuleNotFoundError as e:
        if "triton" not in str(e):
            raise
    triton_stub = types.ModuleType("triton")
    lang_stub = types.ModuleType("triton.language")
    identity = lambda *a, **k: (lambda f: f)   # noqa: E731
    triton_stub.jit = identity
    lang_stub.jit = identity
    lang_stub.constexpr = object               # 签名注解占位
    triton_stub.language = lang_stub
    triton_stub.cdiv = lambda a, b: -(-a // b)
    sys.modules.setdefault("triton", triton_stub)
    sys.modules.setdefault("triton.language", lang_stub)
    return importlib.import_module(P800)


@pytest.fixture
def base_key_env(monkeypatch):
    kernel = _import_p800_kernel()
    monkeypatch.setattr(kernel, "_has_kunlunxin_stack", lambda: True)
    monkeypatch.setattr(kernel, "_device_is_p800", lambda dev: True)
    monkeypatch.setattr(kernel, "_device_ctx", lambda dev: contextlib.nullcontext())
    monkeypatch.setattr(kernel, "_impl", lambda: "triton")
    # CI 无真 triton: _load_erf() 返回 None → 路由落 fallback（launch 计数
    # 恒空）。桩 erf 为非 None（真值仅被 triton kernel 本体使用, fake_launch
    # 不触及）, 让标量/空张量回归按「进 launch」口径运行（审阅 2026-12-10
    # 第 2 点: 隔离导入依赖）。
    monkeypatch.setattr(kernel, "erf", object())
    saved_flag = kernel._BASE_KEY_REGISTERED
    kernel._BASE_KEY_REGISTERED = True
    calls = {"fwd": [], "bwd": []}

    def fake_launch(kernel_fn, n, *args, **kw):
        # fwd: (self, out); bwd: (grad_output, self, dx)——按 CPU 解析公式
        # 产出数值（none/tanh 双模式）, 使「标量参与计算」可断言。
        if len(args) == 2:
            x, out = args
            if kernel_fn is kernel._gelu_fwd_tanh:
                v = 0.5 * x * (1 + torch.tanh(
                    math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))
            else:
                v = torch.nn.functional.gelu(x)
            out.copy_(v)
            calls["fwd"].append(int(n))
        else:
            grad_out, x, dx = args
            if kernel_fn is kernel._gelu_bwd_tanh:
                inner = math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)
                t = torch.tanh(inner)
                du = math.sqrt(2 / math.pi) * (1 + 0.134145 * x ** 2)
                d = 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * du
            else:
                phi = torch.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi)
                cdf = 0.5 * (1 + torch.erf(x / math.sqrt(2)))
                d = cdf + x * phi
            dx.copy_(grad_out * d)
            calls["bwd"].append(int(n))

    monkeypatch.setattr(kernel, "_launch", fake_launch)
    yield kernel, calls
    kernel._BASE_KEY_REGISTERED = saved_flag


def test_gelu_base_key_scalar_computes_not_empty(base_key_env):
    """标量 tensor(1.): 前向必须计算 GELU（≈0.841345）而非返回未写 empty。"""
    kernel, calls = base_key_env
    x = torch.tensor(1.0)
    r = kernel.gelu(x, "none")
    assert r.shape == (), f"标量前向形状 {tuple(r.shape)}"
    assert r.numel() == 1
    assert abs(r.item() - 0.8413447) < 1e-4, f"gelu(1.0)={r.item()}"
    assert calls["fwd"] == [1]


def test_gelu_base_key_zero_element_returns_empty(base_key_env):
    """零元素输入: 无可写 → empty_like 直返（不进入 launch）。"""
    kernel, calls = base_key_env
    x = torch.tensor([], dtype=torch.float32)
    r = kernel.gelu(x, "none")
    assert r.numel() == 0
    assert calls["fwd"] == []


def test_gelu_base_key_scalar_backward_single_tensor(base_key_env):
    """标量反向: 返回**单个** 0 维 Tensor（ATen 契约; 此前返回二元组）。"""
    kernel, calls = base_key_env
    x = torch.tensor(1.0)
    g = torch.tensor(1.0)
    dx = kernel.gelu_backward(g, x, "none")
    assert isinstance(dx, torch.Tensor), f"反向类型 {type(dx)}"
    assert dx.shape == (), f"反向形状 {tuple(dx.shape)}"
    # gelu'(1.0) = Φ(1) + 1·φ(1) ≈ 0.8413 + 0.2420 ≈ 1.0833
    assert abs(dx.item() - 1.0833) < 1e-3, f"gelu'(1.0)={dx.item()}"
    assert calls["bwd"] == [1]


def test_gelu_base_key_zero_element_backward_single_tensor(base_key_env):
    """零元素反向: 单 Tensor 契约（非二元组）。"""
    kernel, calls = base_key_env
    x = torch.tensor([], dtype=torch.float32)
    g = torch.tensor([], dtype=torch.float32)
    dx = kernel.gelu_backward(g, x, "none")
    assert isinstance(dx, torch.Tensor)
    assert dx.numel() == 0
    assert not isinstance(dx, tuple)
    assert calls["bwd"] == []


def test_gelu_base_key_tanh_mode_matches_formula(base_key_env):
    """tanh 模式: 标量前向/反向按 tanh 公式产出（修复对双模式一致）。"""
    kernel, calls = base_key_env
    x = torch.tensor(1.0)
    r = kernel.gelu(x, "tanh")
    expect = 0.5 * x * (1 + torch.tanh(
        math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))
    assert abs(r.item() - expect.item()) < 1e-6
    dx = kernel.gelu_backward(torch.tensor(1.0), x, "tanh")
    assert abs(dx.item() - 1.082964) < 1e-4  # tanh 模式 gelu'(1.0) 解析值
    assert calls["fwd"] == [1] and calls["bwd"] == [1]


# ── #68 复审第 2 点: 基键下回退显式报错（堵重入通道） ────────────────
# 曾回归: 基键（CUDA）注册接管同名算子后, 请求 triton 但前置条件不满足
# （缺 erf/不支持 dtype）时仍走 _fallback → 同键 redispatch 重入自身。
# 修复后: 基键下回退条件成立 → 显式 RuntimeError（生产 AutogradCUDA
# 注册的 native 委托不受影响）。

def test_gelu_base_key_fallback_raises_erf_missing(base_key_env):
    """基键 + triton + erf 缺失: 首次进入即显式报错（不再重入）。"""
    kernel, calls = base_key_env
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(kernel, "erf", None)          # triton 依赖缺失
        x = torch.tensor(1.0)
        with pytest.raises(RuntimeError) as exc_info:
            kernel.gelu(x, "tanh")
        msg = str(exc_info.value)
        assert "前置条件不满足" in msg, msg
        assert "erf 不可用" in msg, msg
        # 不是重入导致（旧缺陷为 RecursionError/二次进入）
        assert "重入自身" not in msg
        assert calls["fwd"] == []                    # 未进 Triton launch
    finally:
        monkey.undo()


def test_gelu_base_key_fallback_raises_unsupported_dtype(base_key_env):
    """基键 + triton + 不支持 dtype: 首次进入即显式报错。"""
    kernel, calls = base_key_env
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(kernel, "erf", object())      # erf 可用
        x = torch.zeros(4, dtype=torch.int64)
        with pytest.raises(RuntimeError) as exc_info:
            kernel.gelu(x, "tanh")
        msg = str(exc_info.value)
        assert "前置条件不满足" in msg, msg
        assert "布局/dtype/规模不合格" in msg, msg
        assert "重入自身" not in msg
        assert calls["fwd"] == []
    finally:
        monkey.undo()


def test_gelu_backward_base_key_fallback_raises_erf_missing(base_key_env):
    """反向同口径: 基键 + triton + erf 缺失 → 显式报错。"""
    kernel, calls = base_key_env
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(kernel, "erf", None)
        x = torch.tensor(1.0)
        g = torch.tensor(1.0)
        with pytest.raises(RuntimeError) as exc_info:
            kernel.gelu_backward(g, x, "none")
        msg = str(exc_info.value)
        assert "前置条件不满足" in msg, msg
        assert "重入自身" not in msg
        assert calls["bwd"] == []
    finally:
        monkey.undo()


def test_production_autograd_fallback_preserved(base_key_env):
    """生产注册（非基键）+ triton 条件不满足 → native 委托照常（保留）。

    纯 CPU 环境无法执行 CUDA 键 redispatch, 故以替身替换 _fallback/
    _fallback_backward 验证「回落确实发生且入参正确」; 真机由 example
    三层覆盖实际数值。"""
    kernel, calls = base_key_env
    # 复位为生产状态: 关闭基键标记（fixture 置 True, 此处改回）
    kernel._BASE_KEY_REGISTERED = False
    monkey = pytest.MonkeyPatch()
    fb_calls = []
    try:
        monkey.setattr(kernel, "erf", None)          # triton 依赖缺失

        def fake_fallback(t, approx):
            fb_calls.append(("gelu", t.shape, approx))
            return torch.nn.functional.gelu(t, approximate=approx)

        def fake_fallback_backward(grad, t, approx):
            fb_calls.append(("gelu_backward", t.shape, approx))
            return torch.nn.functional.gelu(t, approximate=approx) * grad

        monkey.setattr(kernel, "_fallback", fake_fallback)
        monkey.setattr(kernel, "_fallback_backward", fake_fallback_backward)
        x = torch.tensor(1.0)
        r = kernel.gelu(x, "tanh")                   # 回落 native → 正常计算
        expect = torch.nn.functional.gelu(x, approximate="tanh")
        assert torch.allclose(r, expect), f"{r} != {expect}"
        assert fb_calls == [("gelu", torch.Size([]), "tanh")]
        dx = kernel.gelu_backward(torch.tensor(1.0), x, "tanh")
        assert dx.numel() == 1
        assert ("gelu_backward", torch.Size([]), "tanh") in fb_calls
        assert calls["fwd"] == [] and calls["bwd"] == []  # 未进 Triton launch
    finally:
        monkey.undo()
        kernel._BASE_KEY_REGISTERED = True           # 恢复 fixture 语义
