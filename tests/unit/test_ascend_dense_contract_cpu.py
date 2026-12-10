# Ascend dense 公共实现的 CPU 契约回归（issue #72 复审第 1 点）。
#
# 设备校验在 NPU 上生效；这里 monkeypatch 掉 validate，在 CPU 上验证
# 与设备无关的数值/形状契约（复审给出的复现口径）。
import pytest
import torch

import common.ascend_dense as A


def _cpu(monkeypatch):
    monkeypatch.setattr(A, "validate", lambda *a, **k: None)


def test_softmax_long_fp16_dim_reduces_in_fp32(monkeypatch):
    _cpu(monkeypatch)
    x = torch.zeros(65536, dtype=torch.float16)
    ref = torch.softmax(x.float(), -1).to(torch.float16)
    for got in (A.softmax_private(x, -1, False),
                A.softmax(x, -1, torch.float16)):
        assert got.dtype == torch.float16
        assert got.sum().item() == 1.0
        assert got[0].item() == ref[0].item()
        assert torch.allclose(got, ref, rtol=1e-3, atol=1e-6)


def test_softmax_half_to_float_true_long_dim(monkeypatch):
    _cpu(monkeypatch)
    x = torch.zeros(65536, dtype=torch.float16)
    got = A.softmax_private(x, -1, True)
    assert got.dtype == torch.float32
    assert got.sum().item() == 1.0
    assert got[0].item() == torch.softmax(x.float(), -1)[0].item()


def test_softmax_explicit_dtype_casts_input_first(monkeypatch):
    _cpu(monkeypatch)
    x = torch.tensor([10000.0, 10001.0])
    got = A.softmax(x, 0, torch.float16)
    ref = torch.ops.aten.softmax.int(x, 0, torch.float16)
    assert got.dtype == torch.float16
    assert torch.equal(got, ref)
    assert torch.equal(got, torch.tensor([0.5, 0.5], dtype=torch.float16))


def test_softmax_scalar(monkeypatch):
    _cpu(monkeypatch)
    x = torch.tensor(1.0)
    for dim in (0, -1):
        assert A.softmax(x, dim).item() == 1.0
        assert A.softmax_private(x, dim, False).item() == 1.0
        assert A.softmax_private(x, dim, True).item() == 1.0


def test_softmax_scalar_nonfinite_and_overflow(monkeypatch):
    # 复审 #72 第 4 轮: 标量 NaN/±Inf → NaN（不得 ones_like 特判）；
    # 有限 70000. 公开（fp32 归约）→ 1；显式转 fp16 溢出 → NaN。
    _cpu(monkeypatch)
    for v, expected in ((float("nan"), float("nan")),
                        (float("inf"), float("nan")),
                        (float("-inf"), float("nan")),
                        (70000.0, 1.0)):
        t = torch.tensor(v)
        for got in (A.softmax(t, 0),
                    A.softmax_private(t, 0, False),
                    A.softmax_private(t, 0, True)):
            assert torch.isnan(got) if expected != expected \
                else got.item() == expected
        got16 = A.softmax(t, 0, torch.float16)
        ref16 = torch.ops.aten.softmax.int(t, 0, torch.float16)
        assert (torch.isnan(got16) and torch.isnan(ref16)) \
            or torch.equal(got16, ref16)


def test_softmax_explicit_dtype_whitelist(monkeypatch):
    # 复审 #72 第 4 轮: 输出 dtype 限定 fp16/bf16/fp32，int64/bool 转换前拒绝
    _cpu(monkeypatch)
    x = torch.tensor([1.0, 2.0])
    for dt in (torch.int64, torch.bool):
        with pytest.raises(RuntimeError):
            A.softmax(x, 0, dt)


def test_softmax_empty_dim_validation(monkeypatch):
    _cpu(monkeypatch)
    x = torch.empty(0)
    with pytest.raises(IndexError):
        A.softmax(x, 5)
    with pytest.raises(IndexError):
        A.softmax_private(x, 5, False)
    assert A.softmax(x, 0).shape == (0,)
    assert A.softmax_private(x, 0, False).shape == (0,)


def test_softmax_empty_dim(monkeypatch):
    _cpu(monkeypatch)
    x = torch.zeros(2, 0, dtype=torch.float16)
    assert A.softmax_private(x, -1, False).shape == (2, 0)
    assert A.softmax(x, -1, torch.float16).shape == (2, 0)
    xf = torch.zeros(2, 0, dtype=torch.float32)
    assert A.softmax(xf, -1, None).shape == (2, 0)


def test_layer_norm_rejects_shape_mismatch(monkeypatch):
    _cpu(monkeypatch)
    x = torch.randn(2, 3)
    try:
        A.layer_norm(x, [2], None, None)
    except RuntimeError as e:
        assert "normalized_shape" in str(e) or "expected input" in str(e)
    else:  # pragma: no cover
        raise AssertionError("normalized_shape=(2,) 未被拒绝")


def test_layer_norm_rejects_weight_bias_mismatch(monkeypatch):
    _cpu(monkeypatch)
    x = torch.randn(2, 3)
    try:
        A.layer_norm(x, [3], torch.randn(4), None)
    except RuntimeError as e:
        assert "weight" in str(e)
    else:  # pragma: no cover
        raise AssertionError("weight 形状不匹配未被拒绝")
    try:
        A.layer_norm(x, [3], None, torch.randn(2))
    except RuntimeError as e:
        assert "bias" in str(e)
    else:  # pragma: no cover
        raise AssertionError("bias 形状不匹配未被拒绝")


def test_layer_norm_valid_matches_native(monkeypatch):
    _cpu(monkeypatch)
    x = torch.randn(4, 8)
    w = torch.randn(8)
    b = torch.randn(8)
    got = A.layer_norm(x, [8], w, b)
    ref = torch.ops.aten.layer_norm(x, [8], w, b, 1e-5)
    assert torch.allclose(got, ref, rtol=1e-6, atol=1e-6)
