# op 层验证: A1 注册 → 拦截命中 → 精度不变形（GEMM rel）+ 梯度链路。
from __future__ import annotations

import sys
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
ROOT = OP_DIR.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_thead(profile):
    import torch

    from ops.matmul import register as reg
    from ops.matmul.reference import matmul_reference

    dev = profile.torch_device
    reg.CALL_COUNT["matmul"] = 0
    _CALLS = {"n": 0}
    a = torch.randn(64, 128, dtype=torch.bfloat16, device=dev)
    b = torch.randn(128, 96, dtype=torch.bfloat16, device=dev)
    expected_native = torch.matmul(a, b)

    lib = reg.register_a1(profile.dispatch_key, counter=_CALLS, platform=profile.name)
    try:
        # 1) 拦截验证: aten 直调 + torch.matmul + @ 运算符
        before = reg.CALL_COUNT["matmul"]
        out = torch.ops.aten.matmul(a, b)
        assert reg.CALL_COUNT["matmul"] > before, "aten::matmul 未被拦截"
        assert _CALLS["n"] > 0
        torch.testing.assert_close(out, expected_native)
        exp = matmul_reference(a, b).to(dev)
        rel = ((out.float() - exp.float()).abs()
               / exp.float().abs().clamp_min(1.0)).max().item()
        assert rel < 5e-2, f"拦截后精度 rel={rel}"

        before2 = reg.CALL_COUNT["matmul"]
        _ = torch.matmul(a, b)
        assert reg.CALL_COUNT["matmul"] > before2, "torch.matmul 未命中"
        before3 = reg.CALL_COUNT["matmul"]
        _ = a @ b
        assert reg.CALL_COUNT["matmul"] > before3, "@ 运算符未命中"

        # 2) 梯度链路（原生 mm backward 随委托建立）
        ag = torch.randn(16, 32, dtype=torch.float32, device=dev,
                         requires_grad=True)
        bg = torch.randn(32, 16, dtype=torch.float32, device=dev,
                         requires_grad=True)
        torch.ops.aten.matmul(ag, bg).sum().backward()
        assert ag.grad is not None and torch.isfinite(ag.grad).all()

        # 3) 平台边界（如实登记, 不算失败）: inference_mode 下 AutogradCUDA
        #    零命中（known-issues #19.3）
        with torch.inference_mode():
            ai = torch.randn(16, 32, dtype=torch.float16, device=dev)
            bi = torch.randn(32, 16, dtype=torch.float16, device=dev)
            before_i = reg.CALL_COUNT["matmul"]
            torch.ops.aten.matmul(ai, bi)
            hits_i = reg.CALL_COUNT["matmul"] - before_i
        note = f"inference_mode 命中 {hits_i}（known-issues #19.3 边界）"

        return {"ok": True,
                "registered": f"aten::matmul@{profile.dispatch_key}",
                "intercepted_calls": reg.CALL_COUNT["matmul"],
                "inference_mode_note": note}

    finally:
        lib._destroy()


def _run_p800(profile, registration=None):
    import torch
    from ops.matmul.kernel.backends.p800_kunlunxin import matmul_p800
    from ops.matmul.reference import matmul_backward_reference, matmul_reference
    from ops.matmul.register import register_a1
    from ops.matmul.script.check_accuracy import error

    def check(actual, expected):
        value, _ = error(actual, expected)
        assert value <= 5e-2, value
        return value

    dev = profile.torch_device
    generator = torch.Generator().manual_seed(20260929)
    a = torch.randn(2, 1, 33, 65, generator=generator).to(dev, torch.bfloat16)
    b = torch.randn(1, 3, 65, 47, generator=generator).to(dev, torch.bfloat16)
    expected = matmul_reference(a.cpu(), b.cpu())
    gradient = torch.ones_like(expected)
    expected_grad = matmul_backward_reference(a, b, gradient)
    native = torch.matmul(a, b)
    check(native, expected)
    counter = {"n": 0}
    observations = {}
    for label, key, pair in (("AutogradCUDA", "AutogradCUDA", False),
                              ("CUDA", "CUDA", False),
                              ("AutogradCUDA+CUDA", "AutogradCUDA", True)):
        if registration and registration != label:
            continue
        libraries = []
        try:
            libraries.append(register_a1(key, counter=counter, platform=profile.name,
                                         include_inference=pair))
            hits = {}
            for name, mode in (("grad", torch.enable_grad()), ("no_grad", torch.no_grad()),
                               ("inference_mode", torch.inference_mode())):
                with mode:
                    left = a.detach().requires_grad_(name == "grad")
                    right = b.detach().requires_grad_(name == "grad")
                    before = counter["n"]
                    output = torch.ops.aten.matmul.default(left, right)
                    hits[name] = counter["n"] - before
                    if hits[name]:
                        assert torch.equal(output.detach(), matmul_p800(a, b))
                    check(output, expected)
                    if name == "grad":
                        try:
                            grads = torch.autograd.grad(output, (left, right), gradient.to(dev))
                        except RuntimeError as exc:
                            if key != "CUDA":
                                raise
                            hits["grad_error"] = str(exc).splitlines()[0]
                        else:
                            for grad, gold in zip(grads, expected_grad):
                                check(grad, gold)
            if pair:
                assert all(hits.values()), hits
                for need_left in (False, True):
                    left = a.detach().requires_grad_(need_left)
                    right = b.detach().requires_grad_(not need_left)
                    out = left @ right
                    value, = torch.autograd.grad(out, (left if need_left else right,),
                                                 gradient.to(dev))
                    check(value, expected_grad[0 if need_left else 1])
            before = counter["n"]
            assert torch.equal(torch.ones(2, 3) @ torch.ones(3, 2), torch.full((2, 2), 3.0))
            assert counter["n"] == before
            observations[label] = hits
        finally:
            for lib in reversed(libraries):
                lib._destroy()
        before = counter["n"]
        assert torch.equal(native, torch.matmul(a, b)), "native changed after registration cleanup"
        assert counter["n"] == before
    return {"ok": True, "dispatch_hits": observations, "counter_after_cleanup": counter["n"]}


def _run_private_use1(profile):
    import torch

    from ops.matmul.reference import matmul_backward_reference, matmul_reference
    from ops.matmul.register import direct_implementation, register_a1
    from ops.matmul.script.check_accuracy import error

    dev = profile.torch_device
    forward, _, _ = direct_implementation(profile)
    generator = torch.Generator(device="cpu").manual_seed(20261209)
    a_cpu = torch.randn(63, 127, generator=generator).to(torch.bfloat16)
    b_cpu = torch.randn(127, 65, generator=generator).to(torch.bfloat16)
    grad_cpu = torch.randn(63, 65, generator=generator).to(torch.bfloat16)
    expected = matmul_reference(a_cpu, b_cpu)
    expected_grads = matmul_backward_reference(a_cpu, b_cpu, grad_cpu)
    a = a_cpu.to(dev)
    b = b_cpu.to(dev)
    grad = grad_cpu.to(dev)
    direct = forward(a, b)
    assert error(direct, expected)[0] <= 5e-2

    counter = {"n": 0}
    lib = register_a1(profile.dispatch_key, counter=counter,
                      platform=profile.name)
    hits = {}
    try:
        for mode in ("grad", "no_grad", "inference_mode"):
            before = counter["n"]
            if mode == "grad":
                left = a.detach().requires_grad_(True)
                right = b.detach().requires_grad_(True)
                out = torch.ops.aten.matmul.default(left, right)
                grads = torch.autograd.grad(out, (left, right), grad)
                assert all(error(got, ref)[0] <= 5e-2
                           for got, ref in zip(grads, expected_grads))
            elif mode == "no_grad":
                with torch.no_grad():
                    out = torch.matmul(a, b)
            else:
                with torch.inference_mode():
                    out = torch.ops.aten.matmul.default(a, b)
            hits[mode] = counter["n"] - before
            assert hits[mode] == 1, (profile.name, mode, hits)
            assert error(out, expected)[0] <= 5e-2, (profile.name, mode)

        before = counter["n"]
        assert torch.equal(
            torch.ones(2, 3) @ torch.ones(3, 2),
            torch.full((2, 2), 3.0),
        )
        assert counter["n"] == before, "CPU matmul was intercepted"
    finally:
        lib._destroy()
    return {"ok": True, "dispatch_key": profile.dispatch_key,
            "dispatch_hits": hits, "cpu_isolation": True}


def run(profile):
    if profile.vendor == "kunlunxin":
        return _run_p800(profile)
    if profile.vendor in ("cambricon", "biren", "ascend"):
        return _run_private_use1(profile)
    if profile.vendor == "thead":
        return _run_thead(profile)
    raise ValueError(f"matmul A1 has no backend for {profile.name}")


if __name__ == "__main__":
    from ops.matmul._profile import load_profile
    import argparse

    parser = argparse.ArgumentParser(description="Matmul A1 dispatch and restoration")
    parser.add_argument("profile", nargs="?", default="thead-ppu")
    parser.add_argument("--registration", choices=("AutogradCUDA", "CUDA", "AutogradCUDA+CUDA"))
    parser.add_argument("--with-flaggems", action="store_true")
    args = parser.parse_args()
    profile = load_profile(args.profile)
    if args.registration or args.with_flaggems:
        if profile.vendor != "kunlunxin":
            parser.error("registration selection and FlagGems tests require a P800 profile")
        if args.with_flaggems:
            import torch
            from flag_gems import use_gems

            activation = torch.linspace(-2, 2, 128, device=profile.torch_device)
            expected_gelu = torch.nn.functional.gelu(activation)
            with use_gems(include=["gelu"]):
                print(_run_p800(profile, args.registration))
                actual_gelu = torch.nn.functional.gelu(activation)
                torch.testing.assert_close(actual_gelu, expected_gelu, rtol=5e-3, atol=1e-4)
            torch.testing.assert_close(torch.nn.functional.gelu(activation), expected_gelu)
            print(_run_p800(profile, "AutogradCUDA+CUDA"))
        else:
            print(_run_p800(profile, args.registration))
    else:
        print(run(profile))
