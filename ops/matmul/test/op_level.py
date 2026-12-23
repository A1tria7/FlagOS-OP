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
    from collections import Counter
    from unittest.mock import patch

    import torch
    from ops.matmul.kernel.backends import p800_kunlunxin as backend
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
    dispatch_hits = Counter()
    launcher = backend._matmul_kernel
    launches = 0

    class CountedKernel:
        def __getitem__(self, grid):
            launch = launcher[grid]

            def counted_launch(*args, **kwargs):
                nonlocal launches
                result = launch(*args, **kwargs)
                launches += 1
                return result

            return counted_launch

    original_impl = torch.library.Library.impl

    def register_counted(lib, name, fn, dispatch_key="", **kwargs):
        if lib.ns != "aten" or name != "matmul":
            return original_impl(lib, name, fn, dispatch_key, **kwargs)

        def counted_dispatch(*args):
            dispatch_hits[dispatch_key] += 1
            return fn(*args)

        return original_impl(lib, name, counted_dispatch, dispatch_key, **kwargs)

    def measured_forward(left, right, expected_key, expected_launches):
        before = dispatch_hits.copy()
        before_launches = launches
        before_total = counter["n"]
        with patch.object(backend, "_matmul_kernel", CountedKernel()):
            output = torch.ops.aten.matmul.default(left, right)
            torch.cuda.synchronize(dev)
        routes = dispatch_hits - before
        assert routes == ({expected_key: 1} if expected_key else {}), routes
        assert launches - before_launches == expected_launches, launches - before_launches
        assert counter["n"] - before_total == routes.total()
        return output, {"registration_hits": {key: routes[key] for key in ("CUDA", "AutogradCUDA")},
                        "triton_launches": launches - before_launches}

    for label, key, pair in (("AutogradCUDA", "AutogradCUDA", False),
                              ("CUDA", "CUDA", False),
                              ("AutogradCUDA+CUDA", "AutogradCUDA", True)):
        if registration and registration != label:
            continue
        libraries = []
        try:
            with patch.object(torch.library.Library, "impl", register_counted):
                libraries.append(register_a1(key, counter=counter, platform=profile.name,
                                             include_inference=pair))
            hits = {}
            for name, mode in (("grad", torch.enable_grad()), ("no_grad", torch.no_grad()),
                               ("inference_mode", torch.inference_mode())):
                with mode:
                    left = a.detach().requires_grad_(name == "grad")
                    right = b.detach().requires_grad_(name == "grad")
                    expected_key = key
                    if name == "inference_mode" and key == "AutogradCUDA":
                        expected_key = "CUDA" if pair else None
                    output, hits[name] = measured_forward(left, right, expected_key, int(expected_key is not None))
                    hits[name]["output_error"] = check(output, expected)
                    if name == "grad":
                        try:
                            grads = torch.autograd.grad(output, (left, right), gradient.to(dev))
                        except RuntimeError as exc:
                            known_error = ("Could not run 'aten::matmul_backward' "
                                           "with arguments from the 'CPU' backend")
                            if key != "CUDA" or not str(exc).startswith(known_error):
                                raise
                            hits[name]["gradient_error"] = str(exc).splitlines()[0].split(". This could be", 1)[0]
                        else:
                            hits[name]["gradient_errors"] = [check(grad, gold) for grad, gold in zip(grads, expected_grad)]
            if pair:
                with torch.inference_mode():
                    left = torch.empty((3, 0), device=dev, dtype=a.dtype)
                    right = torch.empty((0, 5), device=dev, dtype=b.dtype)
                    out, hits["zero_k_inference"] = measured_forward(left, right, "CUDA", 0)
                    assert torch.count_nonzero(out.cpu()).item() == 0
                    hits["zero_k_inference"]["output_error"] = check(out, torch.zeros((3, 5), dtype=a.dtype))
                for need_left in (False, True):
                    left = a.detach().requires_grad_(need_left)
                    right = b.detach().requires_grad_(not need_left)
                    out, route = measured_forward(left, right, "AutogradCUDA", 1)
                    hits["left_only" if need_left else "right_only"] = route
                    value, = torch.autograd.grad(out, (left if need_left else right,),
                                                 gradient.to(dev))
                    side = "left" if need_left else "right"
                    hits[f"{side}_only_error"] = check(value, expected_grad[0 if need_left else 1])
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


def _run_biren(profile):
    """Count completed vendor calls independently of pre-supports A1 counts."""
    import torch
    from unittest.mock import patch
    from ops.matmul.kernel.backends import biren

    def keys():
        return {k for k in ("PrivateUse1", "AutogradPrivateUse1")
                if torch._C._dispatch_has_kernel_for_dispatch_key("aten::matmul", k)}

    before = keys()
    with patch.object(biren, "_vendor_mm", wraps=biren._vendor_mm) as mm:
        result = _run_private_use1(profile, mm)
    assert keys() == before, "registration leaked"
    return dict(result, restored=True)


def _run_private_use1(profile, vendor_mm=None):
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
    hits, completed = {}, {}
    try:
        for mode in ("grad", "no_grad", "inference_mode"):
            before = counter["n"]
            if vendor_mm is not None:
                vendor_mm.reset_mock()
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
            if vendor_mm is not None:
                completed[mode] = vendor_mm.call_count
                assert completed[mode] == (3 if mode == "grad" else 1), completed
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
            "dispatch_hits": hits, "cpu_isolation": True,
            **({"vendor_mm_calls": completed} if vendor_mm is not None else {})}


def run(profile):
    if profile.vendor == "kunlunxin":
        return _run_p800(profile)
    if profile.vendor == "biren":
        return _run_biren(profile)
    if profile.vendor in ("cambricon", "ascend"):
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
                with_flaggems = _run_p800(profile, args.registration)
                actual_gelu = torch.nn.functional.gelu(activation)
                torch.testing.assert_close(actual_gelu, expected_gelu, rtol=5e-3, atol=1e-4)
                print({"with_flaggems": with_flaggems})
            torch.testing.assert_close(torch.nn.functional.gelu(activation), expected_gelu)
            print({"after_flaggems": _run_p800(profile, "AutogradCUDA+CUDA")})
        else:
            print(_run_p800(profile, args.registration))
    else:
        print(run(profile))
