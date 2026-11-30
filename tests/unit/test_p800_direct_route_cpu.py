# 基键 CUDA 直调入口的平台路由回归（审阅 2026-12-03 第 1 点）。
#
# 曾回归: 五个 register 的 `*_direct_aten` 硬编码 thead 导入——即使
# platform="p800-kunlunxin", 直调仍进入平头哥的设备校验（审阅 CPU
# 复现: 逐项调用全部命中 thead 设备校验）。修复后: 直调入口按
# _PLATFORM 路由, p800 → kernel.<op>_p800_direct。
#
# 本回归（CPU）: 同时 stub p800 直调（记录调用）与 thead 直调（置炸）,
# 调用注册给 dispatcher 的直调入口本体, 断言实际调用目标 = p800。
from __future__ import annotations

import importlib

import pytest
import torch

FIVE = {
    "linear": ("linear_p800_direct", "linear_ppu_direct",
               lambda da: da(torch.randn(4, 8), torch.randn(8, 2))),
    "layer_norm": ("layer_norm_p800_direct", "layer_norm_ppu_direct",
                   lambda da: da(torch.randn(4, 8), [8],
                                 torch.randn(8), torch.randn(8))),
    "softmax": ("softmax_p800_direct", "softmax_ppu_direct",
                lambda da: da(torch.randn(4, 8), -1, None)),
    "_softmax": ("_softmax_p800_direct_out", "_softmax_ppu_direct_out",
                 lambda da: da(torch.randn(4, 8), -1, False,
                               torch.empty(4, 8))),
    "native_layer_norm": (
        "native_layer_norm_p800_direct_out", "native_layer_norm_ppu_direct_out",
        lambda da: da(torch.randn(4, 8), [8], torch.randn(8), torch.randn(8),
                      1e-5, torch.empty(4, 1), torch.empty(4, 1),
                      torch.empty(4, 1))),
}


@pytest.mark.parametrize("op", list(FIVE))
def test_base_key_direct_routes_to_p800_backend(op, monkeypatch):
    """platform=p800-kunlunxin 的基键直调必须调用 p800 直调实现。"""
    p800_name, thead_name, call = FIVE[op]
    reg = importlib.import_module(f"ops.{op}.register")
    p800k = importlib.import_module(f"ops.{op}.kernel.p800_kunlunxin")
    theadk = importlib.import_module(f"ops.{op}.kernel.thead_ppu")

    called = {"p800": 0, "thead": 0}

    def fake_p800(*a, **k):
        called["p800"] += 1
        return torch.zeros(1)

    def fakethead(*a, **k):
        called["thead"] += 1
        raise AssertionError("直调不应进入平头哥后端")

    monkeypatch.setattr(p800k, p800_name, fake_p800)
    monkeypatch.setattr(theadk, thead_name, fakethead)
    # 绕过设备校验（本测试只验证注册目标, 不验证数值）
    monkeypatch.setattr(p800k, "_validate", lambda *a, **k: None)
    monkeypatch.setattr(theadk, "_validate", lambda *a, **k: None)

    saved_probe, saved_lib = reg._probe_ok, reg._LIB
    try:
        reg._probe_ok = lambda backend: True
        lib = reg.register_a1("CUDA", platform="p800-kunlunxin")
        assert lib is not None
        # 调用注册目标（base_fn = *_direct_aten, dispatcher 实际挂的函数本体）
        direct_aten = getattr(reg, {
            "linear": "linear_direct_aten",
            "layer_norm": "layer_norm_direct_aten",
            "softmax": "softmax_direct_aten",
            "_softmax": "_softmax_direct_aten",
            "native_layer_norm": "native_layer_norm_direct_aten",
        }[op])
        call(direct_aten)
        assert called["p800"] == 1, f"p800 直调未被调用: {called}"
        assert called["thead"] == 0, "直调错误进入平头哥后端"
    finally:
        reg._LIB = None
        reg._probe_ok = saved_probe
        del lib
        _ = saved_lib
