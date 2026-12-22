# P1-1 / P1-2 最小复现单测。CPU 可跑，不需要 MLU。
# 运行: python3 test/test_p_materialization.py
from __future__ import annotations

import math
import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OP_DIR))

import torch  # noqa: E402

from kernel.mlu590_fast_level import _materialize_p  # noqa: E402


def test_p1_1_finite_bias_in_numerator():
    """评审 P1-1: q=k=0, bias=[0,ln3], lse=ln4 → P=[0.25,0.75]"""
    D = 4
    query = torch.zeros(1, 1, 1, D, dtype=torch.float32)
    key = torch.zeros(1, 1, 2, D, dtype=torch.float32)
    bias = torch.tensor([0.0, math.log(3.0)]).view(1, 1, 1, 2)
    lse = torch.tensor([math.log(4.0)]).view(1, 1, 1)

    P = _materialize_p(query, key, lse, is_causal=False, scale=1.0, bias=bias)

    expected = torch.tensor([0.25, 0.75]).view(1, 1, 1, 2)
    err = (P.float() - expected).abs().max().item()
    row_sum = P.float().sum(-1)
    assert err < 1e-6, f"P={P}, expected={expected}, err={err}"
    assert torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-6), \
        f"P row_sum={row_sum}"
    print(f"  [OK] P1-1 finite bias: P={P.flatten().tolist()} "
          f"row_sum={row_sum.flatten().tolist()}")


def test_p1_1_finite_and_neginf_bias_mix():
    """finite/-inf 混合 bias: -inf 位置 P=0, 有限位置行和=1"""
    D = 4
    query = torch.zeros(1, 1, 1, D, dtype=torch.float32)
    key = torch.zeros(1, 1, 3, D, dtype=torch.float32)
    bias = torch.tensor([0.0, math.log(3.0), float("-inf")]).view(1, 1, 1, 3)
    lse = torch.tensor([math.log(4.0)]).view(1, 1, 1)

    P = _materialize_p(query, key, lse, is_causal=False, scale=1.0, bias=bias)

    expected = torch.tensor([0.25, 0.75, 0.0]).view(1, 1, 1, 3)
    err = (P.float() - expected).abs().max().item()
    assert err < 1e-6, f"P={P}, expected={expected}, err={err}"
    print(f"  [OK] P1-1 mixed bias: P={P.flatten().tolist()}")


def test_p1_2_fp16_qk_overflow():
    """评审 P1-2: FP16, D=64, q=k=40, 两相同 key, scale=1/8 → P=[0.5,0.5]"""
    D, q_val, scale = 64, 40.0, 1.0 / 8.0
    query = torch.full((1, 1, 1, D), q_val, dtype=torch.float16)
    key = torch.full((1, 1, 2, D), q_val, dtype=torch.float16)
    # 理论 LSE = raw + log(2)，raw = q^2 * D * scale = 12800
    raw = q_val * q_val * D * scale
    lse = torch.tensor([[raw + math.log(2.0)]], dtype=torch.float32).view(1, 1, 1)

    P = _materialize_p(query, key, lse, is_causal=False, scale=scale, bias=None)

    expected = torch.tensor([0.5, 0.5]).view(1, 1, 1, 2)
    err = (P.float() - expected).abs().max().item()
    assert err < 1e-4, f"P={P}, expected={expected}, err={err}"
    print(f"  [OK] P1-2 FP16 overflow: P={P.flatten().tolist()}")


def test_p1_2_bf16_qk_overflow():
    """同 P1-2，BF16 版"""
    D, q_val, scale = 64, 40.0, 1.0 / 8.0
    query = torch.full((1, 1, 1, D), q_val, dtype=torch.bfloat16)
    key = torch.full((1, 1, 2, D), q_val, dtype=torch.bfloat16)
    raw = q_val * q_val * D * scale
    lse = torch.tensor([[raw + math.log(2.0)]], dtype=torch.float32).view(1, 1, 1)

    P = _materialize_p(query, key, lse, is_causal=False, scale=scale, bias=None)

    expected = torch.tensor([0.5, 0.5]).view(1, 1, 1, 2)
    err = (P.float() - expected).abs().max().item()
    assert err < 1e-3, f"P={P}, expected={expected}, err={err}"
    print(f"  [OK] P1-2 BF16 overflow: P={P.flatten().tolist()}")


if __name__ == "__main__":
    tests = [
        test_p1_1_finite_bias_in_numerator,
        test_p1_1_finite_and_neginf_bias_mix,
        test_p1_2_fp16_qk_overflow,
        test_p1_2_bf16_qk_overflow,
    ]
    failed = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            failed += 1
            print(f"  [FAIL] {t.__name__}: {e}")
    if failed:
        print(f"\n{failed}/{len(tests)} FAILED")
        sys.exit(1)
    print(f"\nAll {len(tests)} passed")
