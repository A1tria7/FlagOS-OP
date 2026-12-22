from __future__ import annotations

import importlib
import types

import pytest
import torch


@pytest.mark.parametrize("module_name", ["mlu590", "biren"])
@pytest.mark.parametrize(
    "shape,weight_shape,bias",
    [
        ((64, 32), (48, 32), True),
        ((2, 7, 32), (48, 32), False),
        ((32,), (48, 32), True),
    ],
)
def test_linear_route_matches_reference_cpu(
    module_name, shape, weight_shape, bias
):
    backend = importlib.import_module(f"ops.linear.kernel.{module_name}")
    torch.manual_seed(20261210)
    x = torch.randn(*shape, dtype=torch.bfloat16)
    w = torch.randn(*weight_shape, dtype=torch.bfloat16) * 0.05
    b = torch.randn(weight_shape[0], dtype=torch.bfloat16) * 0.05 if bias else None
    got = backend._linear_route(x, w, b)
    expected = torch.nn.functional.linear(x, w, b)
    torch.testing.assert_close(got, expected, rtol=5e-2, atol=1e-2)


@pytest.mark.parametrize("module_name", ["mlu590", "biren"])
@pytest.mark.parametrize("weight_one_dimensional", [False, True])
def test_linear_route_noncontiguous_cpu(module_name, weight_one_dimensional):
    backend = importlib.import_module(f"ops.linear.kernel.{module_name}")
    torch.manual_seed(11)
    x = torch.randn(32, 32, 9, dtype=torch.float32).transpose(-1, -2)
    if weight_one_dimensional:
        w = torch.randn(32, dtype=torch.float32)
        b = None
    else:
        w = torch.randn(17, 32, dtype=torch.float32)
        b = torch.randn(17, dtype=torch.float32)
    got = backend._linear_route(x, w, b)
    expected = torch.nn.functional.linear(x, w, b)
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("module_name", ["mlu590", "biren"])
@pytest.mark.parametrize(
    "shape,weight_shape",
    [((2, 0), (5, 0)), ((2, 3, 0), (5, 0)), ((0, 4), (5, 4)), ((2, 4), (0, 4))],
)
def test_linear_route_empty_shapes_cpu(module_name, shape, weight_shape):
    backend = importlib.import_module(f"ops.linear.kernel.{module_name}")
    x = torch.zeros(*shape)
    w = torch.zeros(*weight_shape)
    b = torch.ones(weight_shape[0]) if weight_shape[0] else torch.empty(0)
    got = backend._linear_route(x, w, b)
    expected = torch.nn.functional.linear(x, w, b)
    assert got.shape == expected.shape
    torch.testing.assert_close(got, expected)


@pytest.mark.parametrize(
    "shape,weight_shape,bias",
    [
        ((2, 4), (4,), False),
        ((2, 5), (4, 5), True),
        ((2, 3, 5), (4, 5), True),
    ],
)
def test_biren_linear_backward_route_cpu(shape, weight_shape, bias):
    from ops.linear.kernel.biren import _linear_backward_route

    torch.manual_seed(17)
    x = torch.randn(shape, dtype=torch.float64, requires_grad=True)
    w = torch.randn(weight_shape, dtype=torch.float64, requires_grad=True)
    b = (torch.randn(weight_shape[0], dtype=torch.float64, requires_grad=True)
         if bias else None)
    output = torch.nn.functional.linear(x, w, b)
    grad = torch.randn_like(output)
    inputs = (x, w, b) if bias else (x, w)
    ref = torch.autograd.grad(output, inputs, grad)
    got = _linear_backward_route(
        grad, x.detach(), w.detach(), (True, True, bias), bias, torch.mm
    )
    actual_values = got if bias else got[:2]
    for actual, expected in zip(actual_values, ref):
        torch.testing.assert_close(actual, expected)


def test_biren_tiled_mm_handles_large_feature_count_cpu(monkeypatch):
    from ops.linear.kernel import biren

    torch.manual_seed(29)
    a = torch.randn(5, 6)
    b = torch.randn(6, 11)
    monkeypatch.setattr(biren, "_MAX_VENDOR_DIM", 3)
    got = biren._tiled_mm_2d(a, b, torch.mm)
    torch.testing.assert_close(got, a @ b)


@pytest.mark.parametrize(
    "module_name,platform,probe",
    [
        ("mlu590", "mlu590", "_has_mlu_stack"),
        ("biren", "biren", "_has_biren_stack"),
    ],
)
@pytest.mark.parametrize(
    "dispatch_key", ["AutogradPrivateUse1", "PrivateUse1"]
)
def test_privateuse_registration_installs_both_keys(
    monkeypatch, module_name, platform, probe, dispatch_key
):
    from ops.linear import register as reg

    backend = importlib.import_module(f"ops.linear.kernel.{module_name}")
    monkeypatch.setattr(backend, probe, lambda: True)
    lib = reg.register_a1(dispatch_key, platform=platform)
    try:
        assert "aten/linear/AutogradPrivateUse1" in torch.library._impls
        assert "aten/linear/PrivateUse1" in torch.library._impls
    finally:
        lib._destroy()


def test_linear_platform_selection_preserves_existing_routes(monkeypatch):
    from ops.linear import register as reg

    assert reg._backend_for("AutogradPrivateUse1", "mlu590") is reg._mlu590
    assert reg._backend_for("AutogradPrivateUse1", "cambricon") is reg._mlu590
    assert reg._backend_for("AutogradPrivateUse1", "biren") is reg._biren
    assert reg._backend_for("AutogradCUDA", "p800-kunlunxin") is reg._p800
    assert reg._backend_for("AutogradCUDA", "thead-ppu") is reg._thead

    monkeypatch.setattr(
        reg.importlib.util,
        "find_spec",
        lambda name: object() if name == "torch_mlu" else None,
    )
    assert reg._backend_for("AutogradPrivateUse1") is reg._mlu590
    monkeypatch.setattr(
        reg.importlib.util,
        "find_spec",
        lambda name: object() if name == "torch_br" else None,
    )
    assert reg._backend_for("PrivateUse1") is reg._biren


def test_linear_profiles_select_privateuse_backends(monkeypatch):
    from ops.linear import _profile

    monkeypatch.setattr(
        _profile.importlib,
        "import_module",
        lambda name: types.ModuleType(name),
    )
    mlu = _profile.load_profile("mlu590")
    biren = _profile.load_profile("biren")
    assert (mlu.name, mlu.vendor, mlu.torch_device, mlu.dispatch_key) == (
        "mlu590", "cambricon", "mlu:0", "AutogradPrivateUse1"
    )
    assert (biren.name, biren.vendor, biren.torch_device, biren.dispatch_key) == (
        "biren", "biren", "supa:0", "AutogradPrivateUse1"
    )
