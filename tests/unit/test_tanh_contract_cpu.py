"""tanh 新算子的 CPU 语义与交付契约回归。"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from ops.tanh.reference import tanh_reference

ROOT = Path(__file__).resolve().parents[2]


def test_reference_matches_torch_for_float_and_integer_inputs():
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64,
                  torch.int32, torch.int64, torch.bool):
        if dtype == torch.bool:
            value = torch.tensor([False, True], dtype=dtype)
        else:
            value = torch.tensor([-20, -1, 0, 1, 20], dtype=dtype)
        got = tanh_reference(value)
        expected = torch.tanh(value)
        torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
        assert got.dtype == expected.dtype


def test_reference_special_values_and_type_guard():
    value = torch.tensor([
        -float("inf"), -100.0, -0.0, 0.0, 100.0,
        float("inf"), float("nan"),
    ])
    torch.testing.assert_close(
        tanh_reference(value), torch.tanh(value), equal_nan=True)
    with pytest.raises(TypeError, match="expects a Tensor"):
        tanh_reference([1.0])


def test_registration_contract_contains_dual_keys_and_backward():
    source = (ROOT / "ops/tanh/register.py").read_text(encoding="utf-8")
    assert '("AutogradCUDA", "CUDA")' in source
    assert 'lib.impl("tanh", tanh_aten, key)' in source
    assert "class _TanhFn" in source
    assert "tanh_backward_flaggems" in source


def test_p800_small_boundary_path_is_mask_free_and_clamped():
    source = (ROOT / "ops/tanh/kernel/triton_level.py").read_text(
        encoding="utf-8")
    assert "_tanh_small_no_mask_kernel" in source
    assert "tl.minimum(offsets, N_ELEMENTS - 1)" in source
    boundary = source.split("def _tanh_small_no_mask_kernel", 1)[1].split(
        "def tanh_native", 1)[0]
    assert "mask=" not in boundary
    assert "tl.abs(x)" in boundary
    assert "x == 0.0" in boundary
    assert "_tanh_backward_small_no_mask_kernel" not in source


def test_p800_boundary_path_is_guarded_by_backend_selection():
    source = (ROOT / "ops/tanh/kernel/triton_level.py").read_text(
        encoding="utf-8")
    forward = source.split("def tanh_flaggems", 1)[1].split(
        "def tanh_backward_flaggems", 1)[0]
    assert forward.index("backend = _backend_for") < forward.index(
        "if source.numel() <= 256")
