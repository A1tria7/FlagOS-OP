# P1-1 / P1-2 在 MLU 实机上的端到端验证：fast path vs reference。
# 运行: CUDA_VISIBLE_DEVICES=0 python3 test/test_mlu_p_materialization_e2e.py
#
# 注: sdpa_math 全局约束不允许 attn_mask 与 is_causal=True 并存
# （reference._validate 抛 CAUSAL_MASK_CONFLICT），故 mask 与 causal 的
# 回归拆成两个独立用例，不放在同一个调用里。
#
# P1-2 补充（评审要求）: overflow case 遍历 scale ∈ {1/8, 1}，验证
# 「缩放与 vendor LSE 一致性」。scale=8 不在 fast path 覆盖范围——
# CNNL fused overrideable 的 qk_scale 必须 ∈ (0, 1]，scale>1 时
# _fast_eligible 拒绝并 fallback 到 torch_level（见 case_large_scale_fallback）。
#
# row_sum 容差说明: scale=1 时 score 量级到 1e5，score-LSE 的 FP32
# 大数相消带来 ~2e-3 的 LSE 误差，exp 后 P 行和偏离 0.2%——这是浮点
# 减法的固有精度损失，不是 P1-2 的回归（P1-2 的 bug 会让 P=[0,0]、
# row_sum=0）。容差按 dtype 放宽到半个 ulp 量级。
from __future__ import annotations

import math
import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OP_DIR))

import torch  # noqa: E402
import torch_mlu  # noqa: F401,E402

from kernel.mlu590_fast_level import (  # noqa: E402
    _fast_eligible,
    sdpa_math_mlu590_fast,
)
from kernel.torch_level import sdpa_math_torch  # noqa: E402

DEV = "mlu:0"
TOL_OUT = 2e-2
TOL_P = 2e-2


def _check(tag, q, k, v, row_sum_tol=1e-3, **kw):
    out_f, p_f = sdpa_math_mlu590_fast(q, k, v, **kw)
    out_r, p_r = sdpa_math_torch(q, k, v, **kw)

    e_out = (out_f.float() - out_r.float()).abs().max().item()
    e_p = (p_f.float() - p_r.float()).abs().max().item()
    row_sum = p_f.float().sum(-1)
    rs_min, rs_max = row_sum.min().item(), row_sum.max().item()

    ok = (e_out < TOL_OUT and e_p < TOL_P
          and abs(rs_min - 1.0) < row_sum_tol
          and abs(rs_max - 1.0) < row_sum_tol)
    status = "OK" if ok else "FAIL"
    print(f"  [{status}] {tag}: out_err={e_out:.3e} P_err={e_p:.3e} "
          f"row_sum=[{rs_min:.4f},{rs_max:.4f}] tol={row_sum_tol:.0e}")
    if not ok:
        raise AssertionError(f"{tag} failed")


def case_no_mask():
    """回归: 无 mask 无 causal"""
    D, S = 64, 64
    q = torch.randn(1, 4, S, D, dtype=torch.float16, device=DEV)
    k = torch.randn(1, 4, S, D, dtype=torch.float16, device=DEV)
    v = torch.randn(1, 4, S, D, dtype=torch.float16, device=DEV)
    _check("no-mask", q, k, v)


def case_finite_bias():
    """P1-1 实机: 有限值 float mask"""
    D = 64
    q = torch.zeros(1, 4, 1, D, dtype=torch.float16, device=DEV)
    k = torch.zeros(1, 4, 2, D, dtype=torch.float16, device=DEV)
    v = torch.randn(1, 4, 2, D, dtype=torch.float16, device=DEV)
    bias = torch.tensor([0.0, math.log(3.0)]).view(1, 1, 1, 2) \
        .expand(1, 4, 1, 2).to(DEV)
    _check("finite-bias", q, k, v, attn_mask=bias)


def case_finite_neginf_mix():
    """P1-1 实机: finite/-inf 混合 bias"""
    D = 64
    q = torch.zeros(1, 4, 1, D, dtype=torch.float16, device=DEV)
    k = torch.zeros(1, 4, 3, D, dtype=torch.float16, device=DEV)
    v = torch.randn(1, 4, 3, D, dtype=torch.float16, device=DEV)
    bias = torch.tensor([0.0, math.log(3.0), float("-inf")]) \
        .view(1, 1, 1, 3).expand(1, 4, 1, 3).to(DEV)
    _check("finite-neginf-mix", q, k, v, attn_mask=bias)


def case_fp16_overflow():
    """P1-2 实机: FP16 大幅值 × fast path 合法 scale（1/8, 1）

    scale=1/8: QK*scale=12800，score-LSE=-log(2) 在 FP32 下精确 → row_sum≈1
    scale=1  : QK*scale=102400，score-LSE 大数相消 → row_sum≈0.998
    scale=8 不在 fast path 覆盖（vendor qk_scale 需 ∈ (0,1]），
    见 case_large_scale_fallback。
    """
    D = 64
    for scale in (1.0 / 8.0, 1.0):
        q = torch.full((1, 4, 2, D), 40.0, dtype=torch.float16, device=DEV)
        k = torch.full((1, 4, 2, D), 40.0, dtype=torch.float16, device=DEV)
        v = torch.randn(1, 4, 2, D, dtype=torch.float16, device=DEV)
        _check(f"fp16-overflow-scale{scale:g}", q, k, v,
               row_sum_tol=5e-3, scale=scale)


def case_bf16_overflow():
    """P1-2 实机: BF16 大幅值 × fast path 合法 scale（1/8, 1）"""
    D = 64
    for scale in (1.0 / 8.0, 1.0):
        q = torch.full((1, 4, 2, D), 40.0, dtype=torch.bfloat16, device=DEV)
        k = torch.full((1, 4, 2, D), 40.0, dtype=torch.bfloat16, device=DEV)
        v = torch.randn(1, 4, 2, D, dtype=torch.bfloat16, device=DEV)
        _check(f"bf16-overflow-scale{scale:g}", q, k, v,
               row_sum_tol=1e-2, scale=scale)


def case_large_scale_fallback():
    """scale > 1 时 _fast_eligible 拒绝，fallback 到 torch_level 仍正确

    CNNL fused overrideable 的 qk_scale 必须 ∈ (0, 1]，scale=8 会被
    vendor 拒绝。修复后 _fast_eligible 在入口就拦截，走 torch_level，
    输出仍与 reference 一致（overflow 场景下 P 仍是 [0.5, 0.5] 量级）。
    """
    D = 64
    scale = 8.0
    q = torch.full((1, 4, 2, D), 40.0, dtype=torch.float16, device=DEV)
    k = torch.full((1, 4, 2, D), 40.0, dtype=torch.float16, device=DEV)
    v = torch.randn(1, 4, 2, D, dtype=torch.float16, device=DEV)

    elig = _fast_eligible(q, k, v, None, 0.0, False, None, scale)
    print(f"  [{'OK' if not elig else 'FAIL'}] large-scale eligibility: "
          f"_fast_eligible(scale={scale:g}) = {elig}（应为 False）")
    assert not elig, f"scale={scale} 应被 _fast_eligible 拒绝"

    # fallback 路径的结果仍应与 reference 一致
    _check(f"fp16-overflow-scale{scale:g}-fallback", q, k, v,
           row_sum_tol=5e-3, scale=scale)


def case_bool_mask_gqa():
    """回归: bool mask + GQA（无 causal）"""
    D, S = 64, 64
    q = torch.randn(1, 8, S, D, dtype=torch.float16, device=DEV)
    k = torch.randn(1, 2, S, D, dtype=torch.float16, device=DEV)
    v = torch.randn(1, 2, S, D, dtype=torch.float16, device=DEV)
    mask = (torch.rand(1, 8, S, S, device=DEV) > 0.3)
    _check("bool+gqa", q, k, v, attn_mask=mask, enable_gqa=True)


def case_causal_gqa():
    """回归: causal + GQA（无 mask）"""
    D, S = 64, 64
    q = torch.randn(1, 8, S, D, dtype=torch.float16, device=DEV)
    k = torch.randn(1, 2, S, D, dtype=torch.float16, device=DEV)
    v = torch.randn(1, 2, S, D, dtype=torch.float16, device=DEV)
    _check("causal+gqa", q, k, v, is_causal=True, enable_gqa=True)


if __name__ == "__main__":
    cases = [
        case_no_mask,
        case_finite_bias,
        case_finite_neginf_mix,
        case_fp16_overflow,
        case_bf16_overflow,
        case_large_scale_fallback,
        case_bool_mask_gqa,
        case_causal_gqa,
    ]
    failed = 0
    for c in cases:
        try:
            c()
        except AssertionError as e:
            failed += 1
            print(f"  [FAIL] {c.__name__}: {e}")
    if failed:
        print(f"\n{failed}/{len(cases)} FAILED")
        sys.exit(1)
    print(f"\nAll {len(cases)} passed")
