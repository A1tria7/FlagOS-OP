"""Deterministic matmul performance inputs and forward/backward callables."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import yaml

from ops.matmul.kernel._shape import matrix_inputs
from ops.matmul.reference import matmul_backward_reference, matmul_reference
from ops.matmul.script.gen_golden import make_case

SPEC_PATH = Path(__file__).resolve().parents[1] / "goldendata/inputs_spec.yaml"
# Empty/zero-K shapes remain correctness tests; no GEMM is executed for them.
PERF_CASES = {
    "matrix_tail", "matrix_regular", "batch_tail", "batch_broadcast", "dot",
    "matrix_vector", "vector_matrix", "noncontiguous", "zero_input",
    "large_input", "matrix_tiny", "rank_one",
}
# Five workload/direction pairs, each with native and Triton records.
REGRESSION_WORKLOADS = {
    ("matrix_regular", "float16", "forward"),
    ("matrix_regular", "float16", "backward"),
    ("batch_tail", "bfloat16", "forward"),
    ("batch_broadcast", "bfloat16", "backward"),
    ("noncontiguous", "float32", "backward"),
}


def workloads(profile=None):
    """One fixed seed (the first golden seed) per nonempty shape and dtype."""
    spec = yaml.safe_load(SPEC_PATH.read_text())
    supported = set(
        profile.raw.get("operator_dtypes", spec["dtypes"])
        if profile is not None else spec["dtypes"]
    )
    allowed = set(
        profile.raw.get("perf_cases", PERF_CASES)
        if profile is not None else PERF_CASES
    )
    for ci, case in enumerate(spec["cases"]):
        if case["name"] not in allowed:
            continue
        for di, dtype in enumerate(spec["dtypes"]):
            if dtype not in supported:
                continue
            seed = spec["seed_base"] + (ci * len(spec["dtypes"]) + di) * spec["seeds_per_case"]
            yield case, dtype, seed


def flaggems_entry(case):
    """Find a direct FlagGems 5.0 op with the same forward semantics."""
    a, b = case["a_shape"], case["b_shape"]
    if len(a) == len(b) == 2:
        return "mm"
    if len(a) == len(b) == 3 and a[0] == b[0]:
        return "bmm"
    if len(a) == len(b) == 1:
        return "dot"
    if (len(a), len(b)) in ((2, 1), (1, 2)):
        return "mv"
    return None


def _check_native_dispatch():
    ops = ("matmul", "matmul_backward", "mm", "bmm", "mv", "dot")
    keys = ("CUDA", "AutogradCUDA", "Autograd", "CompositeImplicitAutograd",
            "CompositeExplicitAutograd", "CompositeExplicitAutogradNonFunctional")
    overrides = torch.library._impls.intersection(
        f"aten/{op}/{key}" for op in ops for key in keys
    )
    if overrides:
        raise RuntimeError(f"Native Matmul timing requires unmodified ATen dispatch: {sorted(overrides)}")


def prepare(case, dtype_name, seed, impl, direction, device, profile=None):
    """Prepare/check outside timing; backward measures dA+dB without forward."""
    from ops.matmul.script.check_accuracy import error

    if impl == "backend":
        from ops.matmul.register import direct_implementation

        forward, backward, _ = direct_implementation(profile)
    elif impl == "triton":
        from ops.matmul.kernel.triton_level import matmul_backward_triton, matmul_triton
    elif impl == "native":
        _check_native_dispatch()

    dtype = getattr(torch, dtype_name)
    ca, cb, cg = make_case(case, dtype, seed)
    a, b, grad = (t.to(device) for t in (ca, cb, cg))
    left, right, batch, _, _ = matrix_inputs(ca, cb)
    flops = 2 * math.prod(batch) * left.shape[-2] * left.shape[-1] * right.shape[-1]
    if direction == "forward":
        expected = (matmul_reference(ca, cb),)
        if impl == "backend":
            compute = lambda: (forward(a, b),)
        elif impl == "triton":
            compute = lambda: (matmul_triton(a, b),)
        elif impl == "native":
            compute = lambda: (torch.matmul(a, b),)
        elif impl == "flaggems":
            from flag_gems import ops
            entry = flaggems_entry(case)
            if entry is None:
                raise ValueError("no semantically equivalent FlagGems 5.0 forward entry")
            fn = getattr(ops, entry)
            if entry == "mv" and a.ndim == 1:
                # vector @ matrix is matrix.T @ vector with the same 1D output.
                compute = lambda: (fn(b.transpose(-2, -1), a),)
            else:
                compute = lambda: (fn(a, b),)
        else:
            raise ValueError(impl)
    elif direction == "backward":
        expected = matmul_backward_reference(ca, cb, cg)
        flops *= 2  # Two logical GEMMs; excludes broadcast-reduction FLOPs.
        if impl == "backend":
            compute = lambda: backward(a, b, grad)
        elif impl == "triton":
            compute = lambda: matmul_backward_triton(a, b, grad)
        elif impl == "native":
            a.requires_grad_(True)
            b.requires_grad_(True)
            output = torch.matmul(a, b)
            # Reuse the forward graph; autograd.grad does not accumulate .grad.
            compute = lambda: torch.autograd.grad(output, (a, b), grad, retain_graph=True)
        else:
            raise ValueError("FlagGems backward is not a validated comparison path")
    else:
        raise ValueError(direction)

    errors = [error(got, ref) for got, ref in zip(compute(), expected)]
    zero_tol = 1e-5 if dtype == torch.float32 else 1e-2
    if not all(e <= (zero_tol if zero else 5e-2) for e, zero in errors):
        raise AssertionError((case["name"], dtype_name, impl, direction, errors))

    def call():
        results = compute()
        # Read both gradients to ensure every timed backward call completes.
        for result in results:
            if result.numel():
                result.reshape(-1)[0].item()

    return call, {"flops": flops, "max_check_error": max(e for e, _ in errors)}


def perf_cases(profile):
    from common.perf import PerfCase

    result = []
    implementations = profile.raw.get("perf_implementations")
    if implementations is None:
        implementations = ("triton", "native")
    for case, dtype, seed in workloads(profile):
        for direction in ("forward", "backward"):
            if (profile.vendor == "kunlunxin"
                    and (case["name"], dtype, direction) not in REGRESSION_WORKLOADS):
                continue
            for impl in implementations:
                state = {}

                def make(p, case=case, dtype=dtype, seed=seed,
                         impl=impl, direction=direction, state=state):
                    fn, info = prepare(case, dtype, seed, impl, direction,
                                       p.torch_device, profile=p)
                    state.update(info)
                    return fn

                def derived(ms, state=state):
                    return {"GFLOPS": state["flops"] / ms / 1e6,
                            "max_check_error": state["max_check_error"]}

                label = ("torch" if profile.vendor == "biren"
                         and impl == "backend" else impl)
                result.append(PerfCase(
                    f"ops.matmul.{case['name']}.{dtype}.{direction}.{label}",
                    group="ops", level="kernel", make_fn=make, derived=derived))
    return result
