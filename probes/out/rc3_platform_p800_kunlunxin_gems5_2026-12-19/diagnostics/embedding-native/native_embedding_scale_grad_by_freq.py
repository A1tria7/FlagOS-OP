"""Diagnostic for issue #88 (p800-kunlunxin-gems5 installed check): native embedding behaviour
when scale_grad_by_freq=True. No FlagOS-OP / wheel code is involved: only torch + the vendor
extension (torch_xmlir), i.e. exactly what the un-injected baseline consumer calls
(scripts/verify_installed.py::_consumer, op == "embedding").

One factor is varied at a time. Usage: native_embedding_scale_grad_by_freq.py [device]
"""
import sys

import torch
import torch_xmlir  # noqa: F401  vendor extension first

device = sys.argv[1] if len(sys.argv) > 1 else "cuda:0"
print("torch", torch.__version__, "| device", device, "| device_count", torch.cuda.device_count())


def run(label, fn):
    try:
        out = fn()
    except BaseException as exc:  # noqa: BLE001
        first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        print(f"{label:78s} -> {type(exc).__name__}: {first[:140]}")
        return type(exc).__name__
    if isinstance(out, tuple):
        shapes = [tuple(t.shape) for t in out if isinstance(t, torch.Tensor)]
        finite = all(bool(torch.isfinite(t).all()) for t in out if isinstance(t, torch.Tensor) and t.is_floating_point())
        print(f"{label:78s} -> OK shapes={shapes} finite={finite}")
    else:
        print(f"{label:78s} -> OK")
    return "OK"


def case(scale, grad, mode, where):
    def fn():
        weight = torch.arange(32 * 16, dtype=torch.float32, device=where).reshape(32, 16).div(100).requires_grad_(grad)
        ids = torch.tensor([[1, 1, 3], [2, 0, 4]], device=where)
        if mode == "no_grad":
            with torch.no_grad():
                out = torch.nn.functional.embedding(ids, weight, padding_idx=0, scale_grad_by_freq=scale)
        elif mode == "inference_mode":
            with torch.inference_mode():
                out = torch.nn.functional.embedding(ids, weight, padding_idx=0, scale_grad_by_freq=scale)
        elif mode == "grad":
            out = torch.nn.functional.embedding(ids, weight, padding_idx=0, scale_grad_by_freq=scale)
            g = torch.autograd.grad(out.sum(), weight)[0]
            out = (out, g)
        else:
            out = torch.nn.functional.embedding(ids, weight, padding_idx=0, scale_grad_by_freq=scale)
        return out if isinstance(out, tuple) else (out,)
    return fn


print("\n[1] the exact baseline consumer call: requires_grad=True, scale_grad_by_freq=True, padding_idx=0")
run(f"{device} F.embedding(scale_grad_by_freq=True, requires_grad) forward",
    case(True, True, "plain", device))
run(f"{device} F.embedding(scale_grad_by_freq=True) + autograd.grad",
    case(True, True, "grad", device))

print("\n[2] one factor changed at a time")
run(f"{device} scale_grad_by_freq=True, no_grad", case(True, True, "no_grad", device))
run(f"{device} scale_grad_by_freq=True, inference_mode", case(True, True, "inference_mode", device))
run(f"{device} scale_grad_by_freq=False, forward", case(False, True, "plain", device))
run(f"{device} scale_grad_by_freq=False + autograd.grad", case(False, True, "grad", device))
run(f"{device} scale_grad_by_freq=False, requires_grad=False", case(False, False, "plain", device))

print("\n[3] stock ATen reference on CPU")
run("cpu F.embedding(scale_grad_by_freq=True, requires_grad) forward", case(True, True, "plain", "cpu"))
run("cpu F.embedding(scale_grad_by_freq=True) + autograd.grad", case(True, True, "grad", "cpu"))
