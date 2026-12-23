#!/usr/bin/env python3
"""Verify matmul CPU golden results against a direct or A1 implementation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
import yaml

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent.parent))
from ops.matmul._profile import load_profile  # noqa: E402


def error(actual, expected):
    got = actual.detach().float().cpu()
    ref = expected.detach().float().cpu()
    if got.shape != ref.shape or actual.dtype != expected.dtype:
        return math.inf, False
    if not ref.numel():
        return 0.0, True
    scale = ref.abs().max().item()
    diff = (got - ref).abs().max().item()
    return (diff / scale if scale else diff), scale == 0


def to_device(tensor, device):
    """Move the base values of a broadcast view and restore its zero strides."""
    expanded = [size > 1 and stride == 0 for size, stride in
                zip(tensor.shape, tensor.stride())]
    if not any(expanded):
        return tensor.to(device)
    index = tuple(slice(0, 1) if axis else slice(None) for axis in expanded)
    return tensor[index].to(device).expand(tensor.shape)


def run(profile, impl, golden, dtypes=None, details=None):
    from ops.matmul.register import direct_implementation, register_a1

    path = golden / "index.json"
    if not path.is_file():
        path = golden / "data/index.json"
    index = json.loads(path.read_text())
    tolerance = yaml.safe_load((HERE / "goldendata/inputs_spec.yaml").read_text())["tolerance"]
    counter = {"n": 0}
    if impl.startswith("a1-"):
        key = "AutogradCPU" if profile.vendor == "cpu" else profile.dispatch_key
        registration = register_a1(key, counter=counter,
                                   platform=None if profile.vendor == "cpu" else profile.name,
                                   impl=(None if impl == "a1-backend"
                                         else impl.removeprefix("a1-")))
        fwd, bwd = torch.matmul, None
    else:
        registration = None
        if impl == "triton":
            from ops.matmul.kernel.triton_level import matmul_backward_triton, matmul_triton
            fwd, bwd = matmul_triton, matmul_backward_triton
        elif impl == "torch":
            from ops.matmul.kernel.torch_level import matmul_backward_torch, matmul_torch
            fwd, bwd = matmul_torch, matmul_backward_torch
        elif impl == "backend":
            fwd, bwd, _ = direct_implementation(profile)
        else:
            fwd, bwd = torch.matmul, None

    passed = 0
    worst = 0.0
    selected = 0
    rows = []
    try:
        for entry in index["files"]:
            payload_path = path.parent / entry["file"]
            if hashlib.sha256(payload_path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"golden checksum mismatch: {payload_path}")
            item = torch.load(payload_path, weights_only=True)
            if dtypes and item["dtype"] not in dtypes:
                continue
            selected += 1
            inputs = item.get("inputs")
            if inputs is None:
                inputs = item["self"], item["other"]
            a, b = (to_device(t, profile.torch_device) for t in inputs)
            grad = item.get("grad_output")
            if grad is not None:
                grad = to_device(grad, a.device)
            before = counter["n"]
            if grad is not None and bwd is None:
                a, b = a.requires_grad_(), b.requires_grad_()
            try:
                out = fwd(a, b)
                comparisons = [(out, item["expected"])]
                if grad is not None:
                    ga, gb = bwd(a, b, grad) if bwd else torch.autograd.grad(out, (a, b), grad)
                    comparisons += [(ga, item["grad_a"]), (gb, item["grad_b"])]
            except RuntimeError as exc:
                print(f"FAIL {entry['file']} {tuple(a.shape)} @ {tuple(b.shape)}: "
                      f"{str(exc).splitlines()[0]}")
                rows.append(dict(file=entry["file"], passed=False, exception=str(exc)))
                continue
            errors = [error(actual, expected) for actual, expected in comparisons]
            zero_tol = tolerance["zero_abs"][str(a.dtype).removeprefix("torch.")]
            ok = all(e <= (zero_tol if zero else tolerance["gemm_rel"]) for e, zero in errors)
            if registration is not None and counter["n"] <= before:
                ok = False
            if details is not None:
                rows.append(dict(file=entry["file"], passed=ok, seed=item.get("seed"),
                                 hits=counter["n"] - before,
                                 checks={key: dict(error=value, zero_reference=zero)
                                         for key, (value, zero) in zip(("out", "dA", "dB"), errors)}))
            if ok:
                passed += 1
            else:
                print(f"FAIL {entry['file']} errors={errors}")
            worst = max(worst, *(e for e, _ in errors))
    finally:
        if registration is not None:
            registration._destroy()
    if details is not None:
        with Path(details).open("x") as stream:
            json.dump(dict(impl=impl, selected=selected, passed=passed,
                           cases=rows), stream, indent=2, allow_nan=False)
    total = selected
    calls = f", A1 hits={counter['n']}" if registration is not None else ""
    print(f"matmul {impl} @ {profile.torch_device}: "
          f"{passed}/{total} PASS, worst={worst:.3e}{calls}")
    return bool(total) and passed == total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--details", type=Path, help="new file for per-case output and gradient errors")
    ap.add_argument("--profile")
    ap.add_argument("--device", help="Torch device or local profile name")
    ap.add_argument("--impl", choices=(
        "native", "torch", "triton", "backend",
        "a1-triton", "a1-torch", "a1-backend",
    ), default="native")
    ap.add_argument("--dtype", action="append",
                    choices=("float32", "float16", "bfloat16"))
    ap.add_argument("--golden", type=Path, default=HERE / "goldendata")
    args = ap.parse_args()
    device = args.device
    if device and not device.startswith(("cuda", "cpu")):
        if args.profile:
            ap.error("profile was supplied twice")
        args.profile, device = device, None
    profile = load_profile(args.profile or ("cpu" if device == "cpu" else None))
    if device:
        profile.torch_device = device
    return 0 if run(profile, args.impl, args.golden, dtypes=set(args.dtype or ()), details=args.details) else 1


if __name__ == "__main__":
    raise SystemExit(main())
