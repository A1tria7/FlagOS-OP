# 应用层验证: mini Transformer consumer（matmul 消费位）双跑。
#
# matmul 在 Transformer 里的消费位 = QKV/attention scores/output proj；
# 本 consumer 的 attention scores（Q@K^T）与 proj 均经 aten::matmul。
from __future__ import annotations

import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
ROOT = OP_DIR.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def _build_model(dev, dtype):
    import torch
    import torch.nn as nn

    class MiniAttn(nn.Module):
        """单头 mini-attention: 全部矩阵乘走 aten::matmul（消费位）。"""

        def __init__(self, d=128):
            super().__init__()
            self.q = nn.Linear(d, d)
            self.k = nn.Linear(d, d)
            self.v = nn.Linear(d, d)
            self.proj = nn.Linear(d, d)
            self.d = d

        def forward(self, x):
            q, k, v = self.q(x), self.k(x), self.v(x)
            scores = q @ k.transpose(-1, -2) / (self.d ** 0.5)
            attn = torch.softmax(scores, dim=-1)
            return self.proj(attn @ v)

    torch.manual_seed(20261125)
    return MiniAttn().to(dev).to(dtype).eval()


def _autoregressive(model, x, steps):
    import torch

    with torch.no_grad():
        cur = x.clone()
        for _ in range(steps):
            nxt = model(cur)[:, -1:, :]
            cur = torch.cat([cur, nxt], dim=1)
    return cur


def run(profile):
    import torch

    if profile.vendor == "biren":
        from ops.matmul.test.biren_framework import run as run_biren

        return run_biren(profile)

    from ops.matmul.register import register_a1
    from ops.matmul.script.check_accuracy import error

    dev = profile.torch_device
    dtype = torch.bfloat16
    generator = torch.Generator(device="cpu").manual_seed(19)
    x_cpu = torch.randn(2, 64, 128, generator=generator).to(dtype)

    if profile.vendor == "biren":
        reference_model = _build_model("cpu", dtype)
        with torch.no_grad():
            base_out = reference_model(x_cpu)
        base_cont = _autoregressive(reference_model, x_cpu, 4)
        loss = reference_model(x_cpu).float().pow(2).mean()
        loss.backward()
        base_gq = reference_model.q.weight.grad.detach().clone()
        model = _build_model(dev, dtype)
        model.load_state_dict(reference_model.state_dict())
        x = x_cpu.to(dev)
    else:
        x = x_cpu.to(dev)
        model = _build_model(dev, dtype)
        with torch.no_grad():
            base_out = model(x)
        base_cont = _autoregressive(model, x, 4)
        loss = model(x).float().pow(2).mean()
        loss.backward()
        base_gq = model.q.weight.grad.detach().clone()
        model.zero_grad(set_to_none=True)

    counter = {"n": 0}
    lib = register_a1(profile.dispatch_key, counter=counter, platform=profile.name)
    try:
        with torch.no_grad():
            inj_out = model(x)
        inj_cont = _autoregressive(model, x, 4)
        loss = model(x).float().pow(2).mean()
        loss.backward()
        inj_gq = model.q.weight.grad.detach()
    finally:
        lib._destroy()

    if profile.vendor == "thead":
        out_diff = (inj_out.float() - base_out.float()).abs().max().item()
        grad_diff = (inj_gq.float() - base_gq.float()).abs().max().item()
        assert out_diff == 0.0 and torch.equal(inj_cont, base_cont)
        assert grad_diff < 1e-2
        differences = {"out_diff": out_diff, "continuation_match": True,
                       "grad_max_diff": grad_diff}
    else:
        differences = {
            "out_rel": error(inj_out, base_out)[0],
            "continuation_rel": error(inj_cont[:, x.shape[1]:], base_cont[:, x.shape[1]:])[0],
            "grad_rel": error(inj_gq, base_gq)[0],
        }
        assert all(value <= 5e-2 for value in differences.values()), differences
    assert counter["n"] > 0, "mini-attention never called the registered matmul"
    return {"ok": True, "consumer": "mini-attention (QK^T/AV via matmul, bf16)",
            **differences, "matmul_calls": counter["n"]}


if __name__ == "__main__":
    from ops.matmul._profile import load_profile
    print(run(load_profile(sys.argv[1] if len(sys.argv) > 1 else "thead-ppu")))
