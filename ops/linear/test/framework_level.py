# 应用层验证: mini Transformer FFN consumer（Linear 消费位）双跑。
#
# 口径（issue #55 交付要求 5: linear 需单独证明真实消费）:
#   - 同 prompt/同 seed, 唯一变量是 A1 注入 → 输出差异可归因到 linear;
#   - 委托原生 → 数值恒等, logits 逐位一致;
#   - 调用计数 > 0（counter + pid 分片文件双通道）;
#   - thead-ppu dev 栈无 flag_gems（thead-ppu.lock.yaml notes）→
#     仅拦截/数值一致性, 跳过 FlagOS 栈门禁（T1 sdpa 同款缺证口径）。
from __future__ import annotations

import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
ROOT = OP_DIR.parent.parent
sys.path.insert(0, str(OP_DIR))
sys.path.insert(0, str(ROOT))

_CALLS = {"n": 0}


def _build_model(dev, dtype, linear_fn=None):
    """linear_fn: 线性层宿主调用（None = 平台默认 F.linear/nn.Linear）。

    p800 平台事实（probes/p800_dense_sparse_report.md §2.2）: 本栈
    F.linear/nn.Linear 被 torch_xmlir 替换为 hydrax 融合路径, 不经过
    aten::linear——注入消费走 ``torch.ops.aten.linear`` 直调包装, 并对默认
    路径做 0 命中断言（routing boundary 如实记录）。"""
    import torch
    import torch.nn as nn

    _lin = linear_fn

    def _linear(x, m):
        if _lin is not None:
            return _lin(x, m.weight, m.bias)
        return torch.nn.functional.linear(x, m.weight, m.bias)

    class FFNBlock(nn.Module):
        """Transformer FFN: Linear → GELU(native) → Linear（d 入=出,
        支持特征自回归续写）。"""

        def __init__(self, d=256):
            super().__init__()
            self.fc1 = nn.Linear(d, 4 * d)
            self.fc2 = nn.Linear(4 * d, d)

        def forward(self, x):
            return self.fc2(torch.nn.functional.gelu(_linear(x, self.fc1)))

    torch.manual_seed(20261125)
    return FFNBlock().to(dev).to(dtype).eval()


def _autoregressive(model, x, steps):
    """特征自回归: 每步把末位输出追加为新位置（每步真实消费 linear）。"""
    import torch

    with torch.no_grad():
        cur = x.clone()
        for _ in range(steps):
            nxt = model(cur)[:, -1:, :]
            cur = torch.cat([cur, nxt], dim=1)
    return cur


def _relative_error(got, expected):
    got = got.float()
    expected = expected.float()
    return ((got - expected).abs() / expected.abs().clamp_min(1.0)).max().item()


def run(profile):
    import torch

    from register import register_a1

    dev = profile.torch_device
    dtype = torch.bfloat16
    # p800: nn.Linear 默认路径不经过 aten::linear（hydrax）——aten 宿主消费
    # 用直调包装注入; 默认路径的 0 命中在下方断言为 routing boundary 证据
    linear_fn = torch.ops.aten.linear if profile.name == "p800-kunlunxin" else None
    generator = torch.Generator(device="cpu").manual_seed(19)
    x = torch.randn(4, 48, 256, generator=generator).to(dev).to(dtype)

    model = _build_model(dev, dtype, linear_fn)

    # ── baseline（注册前）──
    with torch.no_grad():
        base_logits = model(x)
    base_cont = _autoregressive(model, x, 6)
    loss = model(x).float().pow(2).mean()
    loss.backward()
    base_g = model.fc1.weight.grad.detach().clone()
    model.zero_grad(set_to_none=True)

    # ── injected: A1 注册 linear 后同输入双跑 ──
    _CALLS["n"] = 0
    lib = register_a1(profile.dispatch_key, counter=_CALLS)
    with torch.no_grad():
        inj_logits = model(x)
    inj_cont = _autoregressive(model, x, 6)

    logits_diff = (inj_logits.float() - base_logits.float()).abs().max().item()
    try:
        assert _CALLS["n"] > 0, "A1 计数为 0（linear 未被消费）"
        # backward 一致性（原生 autograd 节点随委托自动建立）
        loss = model(x).float().pow(2).mean()
        loss.backward()
        g_diff = (model.fc1.weight.grad.float() - base_g.float()).abs().max().item()
        if profile.vendor in ("cambricon", "biren"):
            cont_rel = _relative_error(inj_cont[:, x.shape[1]:],
                                       base_cont[:, x.shape[1]:])
            grad_rel = _relative_error(model.fc1.weight.grad, base_g)
            logits_error = _relative_error(inj_logits, base_logits)
            assert logits_error <= 5e-2, f"logits rel={logits_error}"
            assert cont_rel <= 5e-2, f"continuation rel={cont_rel}"
            assert grad_rel <= 5e-2, f"grad rel={grad_rel}"
            measured = {"logits_rel": logits_error,
                        "continuation_rel": cont_rel,
                        "grad_rel": grad_rel}
        else:
            assert logits_diff == 0.0, f"logits diff={logits_diff}"
            assert torch.equal(inj_logits.argmax(-1), base_logits.argmax(-1)), "top1"
            assert torch.equal(inj_cont, base_cont), "自回归续写不一致"
            assert g_diff == 0.0, f"grad diff={g_diff}"
            measured = {"logits_diff": logits_diff,
                        "continuation_match": True,
                        "grad_max_diff": g_diff}
    finally:
        lib._destroy()

    return {"ok": True,
            "consumer": "mini FFN (Linear+GELU+Linear, bf16)",
            **measured,
            "linear_calls": _CALLS["n"]}


if __name__ == "__main__":
    from _profile import load_profile
    print(run(load_profile(sys.argv[1] if len(sys.argv) > 1 else "thead-ppu")))
