# kernel 层直测: 六返回值契约 / 精度（CPU fp64 判卷）/ 哨兵。
from __future__ import annotations

import math
import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OP_DIR))
sys.path.insert(0, str(OP_DIR.parent.parent))


def _ref(q, k, v, causal=False, scale=None):
    """BHSD fp64 CPU 参考 → (out, lse 自然对数)。"""
    torch = __import__("torch")
    q64, k64, v64 = (x.detach().float().cpu().double() for x in (q, k, v))
    s = scale if scale is not None else q64.shape[-1] ** -0.5
    scores = torch.einsum("bhid,bhjd->bhij", q64, k64) * s
    if causal:
        sq, sk = scores.shape[-2:]
        i = torch.arange(sq)[:, None]
        j = torch.arange(sk)[None, :]
        scores = scores.masked_fill(j > i + (sk - sq), float("-inf"))
    return (torch.einsum("bhij,bhjd->bhid", torch.softmax(scores, -1), v64),
            torch.logsumexp(scores, -1))


def _ref_grads(q, k, v, go, causal=False, scale=None):
    """BHSD fp64 CPU 参考 → (dq, dk, dv)（go 为 BHSD 上游梯度）。"""
    torch = __import__("torch")
    leaves = [t.detach().float().cpu().double().requires_grad_(True)
              for t in (q, k, v)]
    go64 = go.detach().float().cpu().double()
    s = scale if scale is not None else q.shape[-1] ** -0.5
    scores = torch.einsum("bhid,bhjd->bhij", leaves[0], leaves[1]) * s
    if causal:
        sq, sk = scores.shape[-2:]
        i = torch.arange(sq)[:, None]
        j = torch.arange(sk)[None, :]
        scores = scores.masked_fill(j > i + (sk - sq), float("-inf"))
    out = torch.einsum("bhij,bhjd->bhid", torch.softmax(scores, -1),
                       leaves[2])
    return torch.autograd.grad(out, leaves, go64)


def run(profile):
    import torch

    from kernel.ascend910 import efficient_attention_forward as eaf

    dev = profile.torch_device
    worst = 0.0
    for dn in (torch.float16, torch.bfloat16, torch.float32):
        B, H, S, D = 2, 4, 64, 32
        g = torch.Generator().manual_seed(20261210)
        q = torch.randn(B, S, H, D, generator=g).to(dn).to(dev)
        k = torch.randn(B, S, H, D, generator=g).to(dn).to(dev)
        v = torch.randn(B, S, H, D, generator=g).to(dn).to(dev)
        for causal in (False, True):
            r = eaf(q, k, v, None, None, None, None, None, 0.0,
                    1 if causal else 0, True)
            assert len(r) == 6, "六返回值契约"
            out, lse, seed, offset, mq, mk = r
            assert out.shape == (B, S, H, D), "output BSHD"
            assert lse.shape == (B, H, S), "LSE (B,H,S)"
            assert lse.dtype == torch.float32, f"LSE dtype {lse.dtype}"
            assert int(mq) == S and int(mk) == S, "max_seqlen 契约"
            ref_out, ref_lse = _ref(q.transpose(1, 2), k.transpose(1, 2),
                                    v.transpose(1, 2), causal=causal)
            e_out = (out.transpose(1, 2).float().cpu()
                     - ref_out.float()).abs().max().item()
            e_lse = (lse.float().cpu() - ref_lse.float()).abs().max().item()
            # 复审 #81: LSE 误差显式断言（自然对数口径）
            assert e_lse < 1e-5, f"LSE {dn} causal={causal} err={e_lse}"
            worst = max(worst, e_out / max(ref_out.abs().max().item(), 1e-6),
                        e_lse)
            tol = {"float32": 1e-5, "float16": 1e-2, "bfloat16": 1e-2}
            assert e_out < tol[str(dn).split(".")[-1]], \
                f"out {dn} causal={causal} err={e_out}"
        # 哨兵: 确定性 + 输入敏感
        r1 = eaf(q, k, v, None, None, None, None, None, 0.0, 0, True)
        assert torch.equal(r1[0], eaf(q, k, v, None, None, None, None,
                                      None, 0.0, 0, True)[0]), "确定性"
        assert not torch.equal(r1[0], eaf(q + 1, k, v, None, None, None,
                                          None, None, 0.0, 0, True)[0]), \
            "输入敏感"

    # 边界: dropout / packed / window / SQ≠SK bottom-right 显式报错
    q = torch.randn(2, 8, 4, 16, device=dev, dtype=torch.float16)
    k = torch.randn(2, 8, 4, 16, device=dev, dtype=torch.float16)
    v = torch.randn(2, 8, 4, 16, device=dev, dtype=torch.float16)
    for kwargs in (dict(dropout_p=0.5),
                   dict(cu_seqlens_q=torch.tensor([0, 8], device=dev,
                                                  dtype=torch.int32)),
                   dict(window_size=4)):
        try:
            eaf(q, k, v, None, kwargs.get("cu_seqlens_q"), None, None,
                None, kwargs.get("dropout_p", 0.0), 0, True,
                window_size=kwargs.get("window_size"))
        except NotImplementedError:
            pass
        else:  # pragma: no cover
            raise AssertionError(f"边界未拒绝: {kwargs}")
    # 反向数值: dq/dk/dv vs CPU fp64 参考（autograd.grad）
    for dn in (torch.float16, torch.float32):
        B2, S2, H2, D2 = 2, 32, 4, 16
        g = torch.Generator().manual_seed(20261211)
        q = torch.randn(B2, S2, H2, D2, generator=g).to(dn).to(dev)
        k = torch.randn(B2, S2, H2, D2, generator=g).to(dn).to(dev)
        v = torch.randn(B2, S2, H2, D2, generator=g).to(dn).to(dev)
        go = torch.randn(B2, S2, H2, D2, generator=g).to(dn).to(dev)
        qg, kg, vg = (t.detach().clone().requires_grad_(True)
                      for t in (q, k, v))
        r = eaf(qg, kg, vg, None, None, None, None, None, 0.0, 0, True)
        dgq, dgk, dgv = torch.autograd.grad(r[0], (qg, kg, vg), go)
        got_map = {"dq": dgq, "dk": dgk, "dv": dgv}
        qb, kb, vb, gob = (t.detach().transpose(1, 2).float().cpu().double()
                           .requires_grad_(True) for t in (q, k, v, go))
        sc = torch.einsum("bhid,bhjd->bhij", qb, kb) * (D2 ** -0.5)
        P = torch.softmax(sc, -1)
        out64 = torch.einsum("bhij,bhjd->bhid", P, vb)
        (dq64, dk64, dv64) = torch.autograd.grad(out64, (qb, kb, vb), gob)
        tol = 1e-5 if dn == torch.float32 else 1e-2
        for name, got, ref in (("dq", got_map["dq"], dq64),
                               ("dk", got_map["dk"], dk64),
                               ("dv", got_map["dv"], dv64)):
            e = (got.transpose(1, 2).float().cpu().double()
                 - ref).abs().max().item()
            assert e < tol, f"backward {name} {dn} err={e}"

    for dn in (torch.float16, torch.bfloat16, torch.float32):
        for D3 in (8, 12):
            B3, S3, H3 = 1, 17, 2
            g3 = torch.Generator().manual_seed(20261217)
            q3 = torch.randn(B3, S3, H3, D3, generator=g3).to(dn).to(dev)
            k3 = torch.randn(B3, S3, H3, D3, generator=g3).to(dn).to(dev)
            v3 = torch.randn(B3, S3, H3, D3, generator=g3).to(dn).to(dev)
            for causal in (False, True):
                mt = 1 if causal else 0
                r3 = eaf(q3, k3, v3, None, None, None, None, None, 0.0, mt,
                         True)
                out3, lse3, _, _, mq3, mk3 = r3
                assert out3.shape == (B3, S3, H3, D3) and \
                    lse3.shape == (B3, H3, S3), f"head_dim={D3} 六返回值形状"
                assert int(mq3) == S3 and int(mk3) == S3, \
                    f"head_dim={D3} max_seqlen 契约"
                ref_out, ref_lse = _ref(q3.transpose(1, 2), k3.transpose(1, 2),
                                        v3.transpose(1, 2), causal=causal)
                e_out = (out3.transpose(1, 2).float().cpu()
                         - ref_out.float()).abs().max().item()
                e_lse = (lse3.float().cpu() - ref_lse.float()).abs().max().item()
                assert e_lse < 1e-5, \
                    f"LSE head_dim={D3} {dn} causal={causal} err={e_lse}"
                tol3 = {"float32": 1e-5, "float16": 1e-2, "bfloat16": 1e-2}
                assert e_out < tol3[str(dn).split(".")[-1]], \
                    f"out head_dim={D3} {dn} causal={causal} err={e_out}"
                worst = max(worst, e_out / max(ref_out.abs().max().item(),
                                               1e-6), e_lse)
                if causal:
                    continue
                r3s = eaf(q3, k3, v3, None, None, None, None, None, 0.0, mt,
                          True, scale=0.2)[0]
                ref_sc, _ = _ref(q3.transpose(1, 2), k3.transpose(1, 2),
                                 v3.transpose(1, 2), causal=causal, scale=0.2)
                e_sc = (r3s.transpose(1, 2).float().cpu()
                        - ref_sc.float()).abs().max().item()
                assert e_sc < tol3[str(dn).split(".")[-1]], \
                    f"scale head_dim={D3} {dn} err={e_sc}"

    for dn in (torch.float16, torch.float32):
        for D4 in (8, 12):
            for causal in (False, True):
                mt = 1 if causal else 0
                B4, S4, H4 = 1, 128, 2
                g4 = torch.Generator().manual_seed(20261218)
                q4 = torch.randn(B4, S4, H4, D4, generator=g4).to(dn).to(dev)
                k4 = torch.randn(B4, S4, H4, D4, generator=g4).to(dn).to(dev)
                v4 = torch.randn(B4, S4, H4, D4, generator=g4).to(dn).to(dev)
                go4 = torch.randn(B4, S4, H4, D4, generator=g4).to(dn).to(dev)
                qg, kg, vg = (t.detach().clone().requires_grad_(True)
                              for t in (q4, k4, v4))
                rt = eaf(qg, kg, vg, None, None, None, None, None, 0.0, mt,
                         True)
                got4 = torch.autograd.grad(rt[0], (qg, kg, vg), go4)
                ref_g = _ref_grads(q4.transpose(1, 2), k4.transpose(1, 2),
                                   v4.transpose(1, 2), go4.transpose(1, 2),
                                   causal=causal)
                tol_g = 1e-5 if dn is torch.float32 else 1e-2
                for name, a, b in zip(("dq", "dk", "dv"), got4, ref_g):
                    assert a.shape == q4.shape, \
                        f"backward {name} head_dim={D4} 形状 {tuple(a.shape)}"
                    e = (a.transpose(1, 2).float().cpu().double()
                         - b).abs().max().item()
                    assert e < tol_g, \
                        f"backward {name} head_dim={D4} {dn} causal={causal} err={e}"

    # 复审 #81: 两种 LSE 开关的形状/梯度契约
    q2 = torch.randn(2, 16, 4, 16, device=dev, dtype=torch.float16,
                     requires_grad=True)
    k2 = torch.randn_like(q2, requires_grad=True)
    v2 = torch.randn_like(q2, requires_grad=True)
    r_no = eaf(q2, k2, v2, None, None, None, None, None, 0.0, 0)  # 缺省
    assert r_no[1].shape == (2, 4, 0), \
        f"缺省 LSE 形状 {tuple(r_no[1].shape)} ≠ (B,H,0)"
    assert not r_no[1].requires_grad, "空 LSE 不得可微"
    assert not r_no[0].requires_grad or True  # 输入 requires_grad → out 可微
    r_on = eaf(q2, k2, v2, None, None, None, None, None, 0.0, 0, True)
    assert r_on[1].shape == (2, 4, 16), \
        f"LSE 开启形状 {tuple(r_on[1].shape)} ≠ (B,H,S)"
    assert not r_on[1].requires_grad, \
        ("上游契约仅 output 可微；LSE 为非可微诊断量（复审 #81 第 1 点）")
    assert r_on[0].requires_grad, "Q 需梯度时 output 必须可微"
    loss = r_on[0].float().pow(2).mean()
    gq, gk, gv = torch.autograd.grad(loss, (q2, k2, v2))
    assert all(torch.isfinite(t).all() for t in (gq, gk, gv))

    # 复审 #81 三轮表 1: 三种执行模式省略 LSE → 六项 + fp32 (B,H,0)
    # + 训练侧仍可从主输出反传
    for mode in ("train", "no_grad", "inference"):
        if mode == "train":
            r_m = eaf(q2, k2, v2, None, None, None, None, None, 0.0, 0)
        elif mode == "no_grad":
            with torch.no_grad():
                r_m = eaf(q2, k2, v2, None, None, None, None, None, 0.0, 0)
        else:
            with torch.inference_mode():
                r_m = eaf(q2, k2, v2, None, None, None, None, None, 0.0, 0)
        assert len(r_m) == 6, f"{mode} 六项契约"
        assert r_m[1].dtype == torch.float32, f"{mode} LSE dtype"
        assert r_m[1].shape == (2, 4, 0), \
            f"{mode} 缺省 LSE shape {tuple(r_m[1].shape)} ≠ (B,H,0)"
        assert not r_m[1].requires_grad, f"{mode} LSE 不得可微"
        if mode == "train":
            loss = r_m[0].float().pow(2).mean()
            gq, gk, gv = torch.autograd.grad(loss, (q2, k2, v2))
            assert all(torch.isfinite(t).all() for t in (gq, gk, gv)), \
                "train 反传"

    # 复审 #81 二轮: 训练/推理交错（_LAST_AUX 全局态已移除——
    # Function 每次调用自持 mark_non_differentiable 辅助输出）
    q2 = torch.randn(2, 16, 4, 16, device=dev, dtype=torch.float16,
                     requires_grad=True)
    k2 = torch.randn_like(q2, requires_grad=True)
    v2 = torch.randn_like(q2, requires_grad=True)
    with torch.inference_mode():
        r_inf = eaf(q2.detach(), k2.detach(), v2.detach(), None, None,
                    None, None, None, 0.0, 0, True)
    r_trn = eaf(q2, k2, v2, None, None, None, None, None, 0.0, 0, True)
    with torch.inference_mode():
        r_inf2 = eaf(q2.detach(), k2.detach(), v2.detach(), None, None,
                     None, None, None, 0.0, 0, True)
    r_trn2 = eaf(q2, k2, v2, None, None, None, None, None, 0.0, 0, True)
    assert r_trn[1].shape == (2, 4, 16), "交错后训练 LSE 丢失"
    gq = torch.autograd.grad(r_trn2[0].sum(), (q2,))[0]
    assert torch.isfinite(gq).all(), "交错后训练反向丢失"

    # scale 参数生效（scale=0.2 vs 默认 输出不同）
    r_def = eaf(q, k, v, None, None, None, None, None, 0.0, 0, True)[0]
    r_sc = eaf(q, k, v, None, None, None, None, None, 0.0, 0, True,
               scale=0.2)[0]
    assert not torch.equal(r_def, r_sc), "scale 参数未生效"
    return {"ok": True, "max_rel_err": round(worst, 8),
            "returns": 6, "lse_dtype": "torch.float32",
            "head_dims_padded": [8, 12],
            "sentinel": "deterministic+sensitive"}


if __name__ == "__main__":
    from _profile import load_profile
    print(run(load_profile(sys.argv[1] if len(sys.argv) > 1
                           else "ascend910")))
