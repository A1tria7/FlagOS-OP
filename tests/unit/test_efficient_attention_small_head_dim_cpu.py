"""issue #86 回归（CPU）：efficient_attention 在 head_dim < 16 时的零填充路径。

用纯 torch 的 FlagGems 替身驱动真实的 kernel/ascend910.py 入口。替身复刻底层
契约（BHSD、四返回值、自然对数 LSE、grad_input_mask）和块大小约束
（next_power_of_2(head_dim) < 16 即抛错）。去掉适配层的零填充或显式 scale，
下列用例即变红。
"""
import contextlib
import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT / "ops" / "efficient_attention" / "kernel" / "ascend910.py"


def _next_power_of_2(n):
    return 1 << (n - 1).bit_length()


def _math(q, k, v, causal, scale):
    """BHSD fp64 数学参考 → (out BHSD, LSE (B,H,S) 自然对数)。"""
    q64, k64, v64 = (t.double() for t in (q, k, v))
    scores = torch.einsum("bhid,bhjd->bhij", q64, k64) * scale
    if causal:
        sq, sk = scores.shape[-2:]
        i = torch.arange(sq)[:, None]
        j = torch.arange(sk)[None, :]
        scores = scores.masked_fill(j > i + (sk - sq), float("-inf"))
    return (torch.einsum("bhij,bhjd->bhid", torch.softmax(scores, -1), v64),
            torch.logsumexp(scores, -1))


def _ref_bshd(q, k, v, causal, scale):
    out, lse = _math(q.detach().transpose(1, 2), k.detach().transpose(1, 2),
                     v.detach().transpose(1, 2), causal, scale)
    return out.transpose(1, 2), lse


def _ref_grads(q, k, v, go, causal, scale):
    leaves = [t.detach().clone().requires_grad_(True) for t in (q, k, v)]
    with torch.enable_grad():
        out, _ = _math(*leaves, causal, scale)
        return torch.autograd.grad(out, leaves, go)


class _FakeFlagGems:
    def __init__(self):
        self.forward_calls = []
        self.backward_calls = []

    @staticmethod
    def _block_guard(t):
        if _next_power_of_2(t.shape[-1]) < 16:
            raise RuntimeError(
                "CompileTimeAssertionFailure: BLOCK_N <= HEAD_DIM "
                f"(head_dim={t.shape[-1]})")

    def forward(self, q, k, v, bias=None, compute_log_sumexp=False,
                dropout_p=0.0, is_causal=False, scale=None):
        self._block_guard(q)
        if scale is None:
            scale = 1.0 / math.sqrt(q.shape[-1])
        self.forward_calls.append(
            {"head_dim": q.shape[-1], "scale": scale, "is_causal": bool(is_causal)})
        out, lse = _math(q.detach(), k.detach(), v.detach(),
                         bool(is_causal), scale)
        seed = torch.tensor(0, dtype=torch.int64)
        return out.to(q.dtype), lse.float(), seed, seed.clone()

    def backward(self, grad_out, q, k, v, bias, out, lse, seed, offset,
                 dropout_p, grad_input_mask, is_causal=False, *, scale=None):
        self._block_guard(q)
        if scale is None:
            scale = 1.0 / math.sqrt(q.shape[-1])
        self.backward_calls.append({"head_dim": q.shape[-1], "scale": scale})
        grads = _ref_grads(q, k, v, grad_out, bool(is_causal), scale)
        return tuple(g.to(q.dtype) if need else torch.zeros_like(g)
                     for g, need in zip(grads, grad_input_mask)) + (None,)


def _load_adapter(monkeypatch):
    spec = importlib.util.spec_from_file_location("eff_attn_ascend910_cpu", ADAPTER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "SUPPORTED_DEVICE_TYPES", ("cpu",), raising=True)
    return mod


def _install_fakes(monkeypatch, mod):
    fake = _FakeFlagGems()
    monkeypatch.setattr(mod, "_fg_eff", lambda: fake.forward, raising=True)
    monkeypatch.setattr(mod, "_fg_eff_backward", lambda: fake.backward, raising=True)
    return fake


def _inputs(shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(*shape, generator=g) for _ in range(4)]


@contextlib.contextmanager
def _mode(mode):
    if mode == "no_grad":
        with torch.no_grad():
            yield
    elif mode == "inference":
        with torch.inference_mode():
            yield
    else:
        yield


def _call(mod, q, k, v, custom_mask_type=0, compute_log_sumexp=True, **kwargs):
    return mod.efficient_attention_forward(
        q, k, v, None, None, None, None, None, 0.0, custom_mask_type,
        compute_log_sumexp, **kwargs)


@pytest.mark.parametrize("mode", ["train", "no_grad", "inference"])
@pytest.mark.parametrize("head_dim", [1, 4, 8])
def test_small_head_dim_forward_pads_and_restores_shape(monkeypatch, mode, head_dim):
    mod = _load_adapter(monkeypatch)
    fake = _install_fakes(monkeypatch, mod)
    q, k, v, _ = _inputs((1, 4, 2, head_dim))
    with _mode(mode):
        result = _call(mod, q, k, v)
    assert len(result) == 6
    out, lse, seed, offset, max_q, max_k = result
    assert out.shape == (1, 4, 2, head_dim), "填充不得泄漏到对外形状"
    assert lse.shape == (1, 2, 4) and lse.dtype == torch.float32
    assert seed.shape == () and seed.dtype == torch.int64
    assert offset.shape == () and offset.dtype == torch.int64
    assert (int(max_q), int(max_k)) == (4, 4)
    ref_out, ref_lse = _ref_bshd(q, k, v, False, head_dim ** -0.5)
    torch.testing.assert_close(out.double(), ref_out, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(lse.double(), ref_lse, atol=1e-6, rtol=1e-6)
    assert fake.forward_calls[-1]["head_dim"] == 16, "底层必须收到填充后的 head_dim"
    assert fake.forward_calls[-1]["scale"] == pytest.approx(head_dim ** -0.5), \
        "缺省 scale 必须按原始 head_dim 计算并显式下传"


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("head_dim", [8, 12])
def test_small_head_dim_backward_matches_reference(monkeypatch, head_dim, causal):
    mod = _load_adapter(monkeypatch)
    fake = _install_fakes(monkeypatch, mod)
    q, k, v, go = _inputs((1, 17, 2, head_dim), seed=3)
    qg, kg, vg = (t.clone().requires_grad_(True) for t in (q, k, v))
    result = _call(mod, qg, kg, vg, custom_mask_type=1 if causal else 0)
    assert result[0].shape == q.shape
    assert all(not t.requires_grad for t in result[1:4]), "仅 output 可微"
    got = torch.autograd.grad(result[0], (qg, kg, vg), go)
    scale = head_dim ** -0.5
    ref_out, _ = _ref_bshd(q, k, v, causal, scale)
    torch.testing.assert_close(result[0].detach().double(), ref_out,
                               atol=1e-6, rtol=1e-6)
    reference = _ref_grads(q.transpose(1, 2), k.transpose(1, 2),
                           v.transpose(1, 2), go.transpose(1, 2), causal, scale)
    for name, grad, ref in zip(("dq", "dk", "dv"), got, reference):
        assert grad.shape == q.shape, f"{name} 形状 {tuple(grad.shape)}"
        torch.testing.assert_close(grad.transpose(1, 2).double(),
                                   ref.double(), atol=1e-5, rtol=1e-5)
    assert fake.backward_calls[-1]["head_dim"] == 16
    assert fake.backward_calls[-1]["scale"] == pytest.approx(scale)


def test_small_head_dim_explicit_scale_forwarded_unchanged(monkeypatch):
    mod = _load_adapter(monkeypatch)
    fake = _install_fakes(monkeypatch, mod)
    q, k, v, _ = _inputs((1, 4, 2, 8), seed=5)
    out = _call(mod, q, k, v, scale=0.2)[0]
    assert fake.forward_calls[-1]["scale"] == 0.2
    ref_out, _ = _ref_bshd(q, k, v, False, 0.2)
    torch.testing.assert_close(out.double(), ref_out, atol=1e-6, rtol=1e-6)


def test_small_head_dim_omitted_lse_shape(monkeypatch):
    mod = _load_adapter(monkeypatch)
    _install_fakes(monkeypatch, mod)
    q, k, v, _ = _inputs((1, 4, 2, 8))
    result = _call(mod, q, k, v, compute_log_sumexp=False)
    assert result[1].shape == (1, 2, 0) and result[1].dtype == torch.float32
    assert result[0].shape == (1, 4, 2, 8)


@pytest.mark.parametrize("head_dim", [16, 32])
def test_head_dim_at_least_16_is_not_padded(monkeypatch, head_dim):
    mod = _load_adapter(monkeypatch)
    fake = _install_fakes(monkeypatch, mod)
    q, k, v, _ = _inputs((1, 4, 2, head_dim), seed=7)
    _call(mod, q, k, v)
    assert fake.forward_calls[-1]["head_dim"] == head_dim
    assert fake.forward_calls[-1]["scale"] == pytest.approx(head_dim ** -0.5)
