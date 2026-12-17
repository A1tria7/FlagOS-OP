# 应用层验证: mini attention consumer（直接消费六返回值入口）双跑。
from __future__ import annotations

import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
ROOT = OP_DIR.parent.parent
sys.path.insert(0, str(OP_DIR))
sys.path.insert(0, str(ROOT))

_CALLS = {"n": 0}


def _attn_block(dev, dtype):
    import torch

    class EffAttnBlock(torch.nn.Module):
        """单头自注意力: 直接消费 _efficient_attention_forward 六返回值。"""

        def __init__(self, d=64, h=4):
            super().__init__()
            self.h = h
            self.qkv = torch.nn.Linear(d, 3 * d).to(dev).to(dtype)

        def forward(self, x):
            import torch
            B, S, _ = x.shape
            qkv = self.qkv(x).view(B, S, 3, self.h, -1)
            q, k, v = qkv.permute(2, 0, 3, 1, 4)  # 3×(B,h,S,D)
            qb = q.transpose(1, 2).contiguous()
            kb = k.transpose(1, 2).contiguous()
            vb = v.transpose(1, 2).contiguous()
            r = torch.ops.aten._efficient_attention_forward.default(
                qb, kb, vb, None, None, None, None, None, 0.0, 0, True)
            out = r[0].reshape(B, S, -1)   # r[0] 已是 BSHD
            return out

    torch.manual_seed(20261210)
    return EffAttnBlock().eval()


def run(profile):
    import torch

    from register import register_a1

    dev = profile.torch_device
    dtype = torch.float16
    model = _attn_block(dev, dtype)
    generator = torch.Generator(device="cpu").manual_seed(19)
    x = torch.randn(2, 48, 64, generator=generator).to(dev).to(dtype)

    # ── baseline（注册前）──
    # 注册前原生入口不可用 → baseline 用 reference 组合（fp32 域）产出
    # 语义参考，与注入后的数值按容差对拍
    def _ref_out(x):
        import torch
        qkv = model.qkv(x).view(x.shape[0], x.shape[1], 3, model.h, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).float()
        s = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
        out = (torch.softmax(s, -1) @ v)
        return out.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)

    with torch.no_grad():
        ref = _ref_out(x)
        # 反馈 token 转回输入 dtype 再拼接（fp32 参考计算保留；
        # 复审 #81 第 2 点: 直接拼 fp32 会让下一轮 fp16 Linear 报错）
        ref_next = _ref_out(torch.cat(
            [x, ref[:, -1:, :].to(x.dtype)], dim=1))

    _CALLS["n"] = 0
    lib = register_a1(profile.dispatch_key, counter=_CALLS)
    with torch.no_grad():
        inj = model(x)
        inj_next = model(torch.cat([x, inj[:, -1:, :]], dim=1))
    assert _CALLS["n"] >= 2, "consumer 未真实消费六返回值入口"
    rel = ((inj.float() - ref.float()).abs().max()
           / ref.float().abs().max()).item()
    assert rel < 1e-2, f"consumer 输出 rel={rel}"
    next_rel = ((inj_next.float() - ref_next.float()).abs().max()
                / ref_next.float().abs().max()).item()
    assert next_rel < 1e-2, f"续写 rel={next_rel}"
    # 梯度链路
    model.zero_grad(set_to_none=True)
    xg = x.clone().requires_grad_(True)
    model(xg).float().pow(2).mean().backward()
    assert model.qkv.weight.grad is not None
    assert torch.isfinite(model.qkv.weight.grad).all()
    return {"ok": True,
            "consumer": ("mini self-attention 直接消费 "
                         "aten::_efficient_attention_forward 六返回值"),
            "out_rel": rel, "next_rel": next_rel,
            "calls": _CALLS["n"]}


if __name__ == "__main__":
    from _profile import load_profile
    print(run(load_profile(sys.argv[1] if len(sys.argv) > 1
                           else "ascend910")))
