"""CPU routing and numerical guards, with a simulated fused vendor operator."""
import importlib

import pytest
import torch


@pytest.fixture
def fast(monkeypatch):
    mod = importlib.import_module("ops.sdpa_math.kernel.mlu590_fast_level")
    monkeypatch.setattr(mod, "_has_mlu_stack", lambda: True)
    monkeypatch.setattr(mod, "_has_fused_overrideable", lambda: True)
    monkeypatch.setattr(mod, "SUPPORTED_DEVICE_TYPES", ("cpu",))
    calls = {"vendor": 0, "fallback": 0}
    original = mod.sdpa_math_torch

    def fallback(*args, **kwargs):
        calls["fallback"] += 1
        return original(*args, **kwargs)

    def vendor(q, k, v, *, attn_bias, scale, **kwargs):
        calls["vendor"] += 1
        scores = q.float() @ k.float().transpose(-1, -2) * scale
        if attn_bias is not None:
            scores = scores + attn_bias.float()
        lse = scores.logsumexp(-1)
        probs = torch.softmax(scores, -1).nan_to_num()
        return (probs @ v.float()).to(q.dtype), lse

    monkeypatch.setattr(mod, "sdpa_math_torch", fallback)
    monkeypatch.setattr(torch.ops.aten,
                        "_scaled_dot_product_fused_attention_overrideable", vendor)
    return mod, calls, original


def tensors(dtype):
    q = torch.zeros(1, 1, 1, 1, dtype=dtype)
    k = torch.zeros(1, 1, 2, 1, dtype=dtype)
    v = torch.tensor([1., 3.], dtype=dtype).reshape(1, 1, 2, 1)
    return q, k, v


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [[4096., 4097.], [-100000., -99999.]])
def test_float32_bias_preserves_precision_via_fallback(fast, dtype, bias):
    mod, calls, reference = fast
    q, k, v = tensors(dtype)
    mask = torch.tensor(bias).reshape(1, 1, 1, 2)
    got = mod.sdpa_math_mlu590_fast(q, k, v, mask)
    expected = reference(q, k, v, mask)
    assert calls == {"vendor": 0, "fallback": 1}
    for actual, wanted in zip(got, expected):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
    assert got[1][..., 1].item() > .7


def test_mask_only_requires_grad_preserves_both_output_gradients(fast):
    mod, calls, reference = fast
    q, k, v = tensors(torch.float16)
    mask = torch.tensor([.125, -.25], dtype=torch.float16).reshape(1, 1, 1, 2)
    mask.requires_grad_()
    expected_mask = mask.detach().clone().requires_grad_()
    out, probs = mod.sdpa_math_mlu590_fast(q, k, v, mask)
    ref_out, ref_probs = reference(q, k, v, expected_mask)
    loss = out.float().sum() + probs[..., 0].float().sum()
    ref_loss = ref_out.float().sum() + ref_probs[..., 0].float().sum()
    actual_grad, = torch.autograd.grad(loss, mask)
    expected_grad, = torch.autograd.grad(ref_loss, expected_mask)
    assert calls == {"vendor": 0, "fallback": 1}
    assert actual_grad.abs().max() > 0
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("boolean", [False, True])
def test_supported_mask_still_consumes_vendor(fast, dtype, boolean):
    mod, calls, reference = fast
    q, k, v = tensors(dtype)
    mask = torch.tensor([True, False] if boolean else [0., -1.],
                        dtype=torch.bool if boolean else dtype).reshape(1, 1, 1, 2)
    got = mod.sdpa_math_mlu590_fast(q, k, v, mask)
    expected = reference(q, k, v, mask)
    assert calls == {"vendor": 1, "fallback": 0}
    for actual, wanted in zip(got, expected):
        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_unmasked_lse_fails(fast, bad):
    mod, _, _ = fast
    q, k, _ = tensors(torch.float16)
    lse = torch.full((1, 1, 1), bad)
    with pytest.raises(RuntimeError):
        mod._materialize_p(q, k, lse, False, 1.)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nonfinite_unmasked_score_fails(fast, bad):
    mod, _, _ = fast
    q, k, _ = tensors(torch.float16)
    q[..., 0] = bad
    k[..., 0] = 1.
    with pytest.raises(RuntimeError):
        mod._materialize_p(q, k, torch.zeros(1, 1, 1), False, 1.)


@pytest.mark.parametrize("lse_value", [-float("inf"), float("nan")])
def test_fully_masked_rows_are_zero_even_with_nonfinite_lse(fast, lse_value):
    mod, _, _ = fast
    q, k, _ = tensors(torch.float16)
    bias = torch.full((1, 1, 1, 2), -float("inf"))
    p = mod._materialize_p(q, k, torch.full((1, 1, 1), lse_value),
                           False, 1., bias=bias)
    assert torch.equal(p, torch.zeros_like(p))


def test_partial_mask_zeros_only_masked_entries(fast):
    mod, _, _ = fast
    q, k, _ = tensors(torch.float16)
    p = mod._materialize_p(q, k, torch.zeros(1, 1, 1), False, 1.,
                           bias=torch.tensor([0., -float("inf")]).reshape(1, 1, 1, 2))
    torch.testing.assert_close(p, torch.tensor([1., 0.]).reshape_as(p).to(p.dtype),
                               rtol=0, atol=0)
