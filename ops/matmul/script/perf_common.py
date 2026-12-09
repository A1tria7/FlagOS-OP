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


def workloads():
    """One fixed seed (the first golden seed) per nonempty shape and dtype."""
    spec = yaml.safe_load(SPEC_PATH.read_text())
    for ci, case in enumerate(spec["cases"]):
        if case["name"] not in PERF_CASES:
            continue
        for di, dtype in enumerate(spec["dtypes"]):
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


def prepare(case, dtype_name, seed, impl, direction, device):
    """Prepare/check outside timing; backward measures dA+dB without forward."""
    from ops.matmul.script.check_accuracy import error

    if impl == "triton":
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
        if impl == "triton":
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
        if impl == "triton":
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
        # Native autograd's worker pool adds visible jitter to tiny backward
        # cases on the shared P800 node. Keep this measurement setting local to
        # the native comparison process, so it does not affect other operators.
        if impl == "native" and direction == "backward":
            with torch.autograd.set_multithreading_enabled(False):
                results = compute()
        else:
            results = compute()
        # Read both gradients to ensure every timed backward call completes.
        for result in results:
            if result.numel():
                result.reshape(-1)[0].item()

    return call, {"flops": flops, "max_check_error": max(e for e, _ in errors)}


def perf_cases(profile):
    from common.perf import PerfCase

    result = []
    for case, dtype, seed in workloads():
        for direction in ("forward", "backward"):
            if (case["name"], dtype, direction) not in REGRESSION_WORKLOADS:
                continue
            for impl in ("triton", "native"):
                state = {}

                def make(p, case=case, dtype=dtype, seed=seed,
                         impl=impl, direction=direction, state=state):
                    fn, info = prepare(case, dtype, seed, impl, direction, p.torch_device)
                    state.update(info)
                    return fn

                def derived(ms, state=state):
                    return {"GFLOPS": state["flops"] / ms / 1e6,
                            "max_check_error": state["max_check_error"]}

                result.append(PerfCase(
                    f"ops.matmul.{case['name']}.{dtype}.{direction}.{impl}",
                    group="ops", level="kernel", make_fn=make, derived=derived))
    return result
