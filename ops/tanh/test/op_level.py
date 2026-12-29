"""op 层：双键注册、前反向拦截、dtype 和布局回退。"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OP_DIR))
sys.path.insert(0, str(OP_DIR.parent.parent))

# wt-2026-12-13-fix
# wt <liyanze1560495@hotmail.com>


def run(profile):
    import torch
    from ops.tanh.reference import tanh_reference

    reg = importlib.import_module("ops.tanh.register")
    device = profile.torch_device
    fallback_inputs = {
        "int32": torch.arange(-32, 32, dtype=torch.int32, device=device),
        "int64": torch.arange(-32, 32, dtype=torch.int64, device=device),
        "bool": torch.tensor([False, True], dtype=torch.bool, device=device),
    }
    fallback_expected = {
        name: torch.tanh(value) for name, value in fallback_inputs.items()
    }

    reg.CALL_COUNT["tanh"] = 0
    counter = {"n": 0}
    libs = reg.register_a1(profile.dispatch_key, counter=counter,
                           impl="flaggems", platform=profile.name)
    assert len(libs) == 2
    assert reg._REGISTERED_KEYS == ("AutogradCUDA", "CUDA")

    x = torch.linspace(-12, 12, 65535, dtype=torch.float32,
                       device=device).reshape(257, 255)
    out = torch.tanh(x)
    torch.testing.assert_close(
        out, tanh_reference(x), atol=2e-6, rtol=2e-5)
    assert reg.CALL_COUNT["tanh"] > 0 and counter["n"] > 0

    for dtype, atol in ((torch.float16, 1e-3),
                        (torch.bfloat16, 8e-3),
                        (torch.float32, 2e-6)):
        sample = (torch.randn(2, 64, 4096, dtype=dtype, device=device) * 6)
        got = torch.tanh(sample)
        torch.testing.assert_close(
            got, tanh_reference(sample), atol=atol, rtol=max(atol, 2e-5))

        grad_input = sample.detach().requires_grad_(True)
        grad_output = torch.randn_like(grad_input)
        grad_result = torch.autograd.grad(
            torch.tanh(grad_input), grad_input, grad_output)[0]
        expected_out = tanh_reference(grad_input.detach())
        expected_grad = (
            grad_output.float()
            * (1.0 - expected_out.float() * expected_out.float())
        ).to(dtype)
        torch.testing.assert_close(
            grad_result, expected_grad, atol=atol, rtol=max(atol, 2e-5))

    view = torch.randn(129, 67, device=device).t()
    torch.testing.assert_close(
        torch.tanh(view), tanh_reference(view), atol=2e-6, rtol=2e-5)
    empty = torch.empty(0, 4096, dtype=torch.float16, device=device)
    assert torch.tanh(empty).shape == empty.shape

    for name, value in fallback_inputs.items():
        got = torch.tanh(value)
        assert got.dtype == fallback_expected[name].dtype
        torch.testing.assert_close(got, fallback_expected[name])

    return {
        "ok": True,
        "registered": "aten::tanh@AutogradCUDA+CUDA",
        "impl": "flaggems",
        "intercepted_calls": reg.CALL_COUNT["tanh"],
        "contract_counter": counter["n"],
        "forward_backward": True,
        "fallback_dtypes": list(fallback_inputs),
    }


if __name__ == "__main__":
    from ops.tanh._profile import load_profile
    print(run(load_profile(sys.argv[1] if len(sys.argv) > 1
                           else "p800-kunlunxin-gems5")))
