# P800 layer_norm / native_layer_norm 的 ATen 形状契约回归（issue #88）。
#
# 曾回归: XMLIR 定制的原生 kernel 对非法 normalized_shape 抛 ValueError（ATen
# 契约是 RuntimeError），对与 normalized_shape 不一致的 weight / bias 不做校验、
# 静默接受。P800 后端是纯 redispatch，kernel 级负例因此失败（#88 源码回归 2 条
# failed），且把厂商的不校验行为带给调用方。修复后在委托前显式校验。
#
# 只用 CPU 张量的形状元数据，不需要设备；报错文案与 torch 原生逐字对照。
from __future__ import annotations

import importlib

import pytest
import torch

MODULES = {
    "layer_norm": ("ops.layer_norm.kernel.p800_kunlunxin",
                   ["layer_norm", "layer_norm_stats", "layer_norm_p800_direct"]),
    "native_layer_norm": ("ops.native_layer_norm.kernel.p800_kunlunxin",
                          ["native_layer_norm", "native_layer_norm_p800_direct_out"]),
}


def _bad_cases():
    torch.manual_seed(0)
    x = torch.randn(2, 3)
    w4 = torch.randn(4)
    return [
        ("empty normalized_shape", x, [], None, None),
        ("more dims than input", x, [3, 2, 1], None, None),
        ("normalized_shape mismatch", x, [2], None, None),
        ("normalized_shape mismatch 2-D", torch.randn(2, 3, 4), [2, 3], None, None),
        ("weight shape mismatch", x, [3], w4, None),
        ("bias shape mismatch", x, [3], None, w4),
    ]


BAD_CASES = _bad_cases()


def _aten_message(x, ns, weight, bias):
    try:
        torch.ops.aten.native_layer_norm.default(x, list(ns), weight, bias, 1e-5)
    except RuntimeError as exc:
        return str(exc)
    raise AssertionError("stock ATen accepted an invalid shape")


@pytest.mark.parametrize("module_name", list(MODULES))
@pytest.mark.parametrize("name,x,ns,weight,bias", BAD_CASES, ids=[c[0] for c in BAD_CASES])
def test_invalid_shapes_raise_aten_runtime_error(module_name, name, x, ns, weight, bias):
    kernel = importlib.import_module(MODULES[module_name][0])
    with pytest.raises(RuntimeError) as info:
        kernel._validate_shapes(x, ns, weight, bias)
    assert str(info.value) == _aten_message(x, ns, weight, bias)


@pytest.mark.parametrize("module_name", list(MODULES))
def test_valid_shapes_pass(module_name):
    kernel = importlib.import_module(MODULES[module_name][0])
    x3 = torch.randn(2, 3, 4)
    kernel._validate_shapes(x3, [4], None, None)
    kernel._validate_shapes(x3, (3, 4), torch.randn(3, 4), torch.randn(3, 4))
    kernel._validate_shapes(x3, torch.Size([2, 3, 4]), None, torch.randn(2, 3, 4))
    kernel._validate_shapes(torch.randn(7), [7], torch.randn(7), torch.randn(7))


@pytest.mark.parametrize("module_name", list(MODULES))
def test_forward_entries_call_the_shape_guard(monkeypatch, module_name):
    """每个前向入口都在设备/类型校验之后、委托原生之前调用形状守卫。"""
    module_path, entries = MODULES[module_name]
    kernel = importlib.import_module(module_path)
    monkeypatch.setattr(kernel, "_validate", lambda *a, **k: None)
    calls = []

    def guard(input, normalized_shape, weight, bias):
        calls.append(tuple(normalized_shape))
        raise RuntimeError("shape-guard-reached")

    monkeypatch.setattr(kernel, "_validate_shapes", guard)
    x, w = torch.randn(2, 8), torch.randn(8)
    for entry in entries:
        calls.clear()
        with pytest.raises(RuntimeError, match="shape-guard-reached"):
            if entry.endswith("_out"):
                getattr(kernel, entry)(x, [8], w, w, 1e-5,
                                       torch.empty(0), torch.empty(0), torch.empty(0))
            else:
                getattr(kernel, entry)(x, [8], w, w, 1e-5)
        assert calls == [(8,)], entry
