"""Diagnostic for issue #88 item 2 (linear routing on P800). One scenario per process.

With the UNMODIFIED RC3 wheel installed, the same fp32 inputs go through four entry kinds;
every step (forward / 3-D no-bias / gradients) records its own hit delta, output error and
error text. Routing evidence: the identity of torch.nn.functional.linear and a call counter
wrapped around torch_xmlir's hydra_linear.

  F.linear              natural entry (= torch_xmlir.nn.linear.linear on this stack)
  nn.Linear             module forward (same path)
  torch._C._nn.linear   the stock ATen binding of aten::linear
  aten.linear.default   direct call

Scenarios: native | only_default | only_force (env FORCE_NN_LINEAR=1 set before import) |
all_default. Hits measured after changing the routing are NOT natural-entry hits.

Usage: item2_linear_routing.py <scenario>   (prints one JSON document)
"""
import inspect
import json
import math
import os
import sys

import torch
import torch_xmlir  # noqa: F401  vendor extension first

SCENARIO = sys.argv[1]
torch.cuda.set_device(0)


def tensor(*shape):
    values = [math.sin(i * .37 + .19) * .1 for i in range(math.prod(shape))]
    return torch.tensor(values, dtype=torch.float32).reshape(shape).to("cuda:0")


x, w, b = tensor(2, 8), tensor(4, 8), tensor(4)
x3, w3 = tensor(2, 3, 8), tensor(4, 8)
xg, wg, bg = (t.clone().requires_grad_() for t in (x, w, b))


def err(a, ref):
    d = (a.double() - ref.double()).abs()
    return {"max_abs": float(d.max()), "max_rel": float((d / ref.double().abs().clamp_min(1e-12)).max())}


def grads(fn):
    out = fn(xg, wg, bg)
    return torch.autograd.grad(out.square().sum(), (xg, wg, bg))


module = torch.nn.Linear(8, 4).cuda()
with torch.no_grad():
    module.weight.copy_(w)
    module.bias.copy_(b)
ENTRIES = {
    "F.linear": lambda a, bb, c: torch.nn.functional.linear(a, bb, c),
    "nn.Linear": lambda a, bb, c: module(a),
    "torch._C._nn.linear": lambda a, bb, c: torch._C._nn.linear(a, bb, c),
    "aten.linear.default": lambda a, bb, c: torch.ops.aten.linear.default(a, bb, c),
}

# routing evidence: count hydrax calls and collect Python frames below the natural entry
import torch_xmlir.nn.linear as xlinear  # noqa: E402

hydra = {"calls": 0}
_real_hydra = xlinear.hydra_linear


def _counting_hydra(*args, **kwargs):
    hydra["calls"] += 1
    return _real_hydra(*args, **kwargs)


xlinear.hydra_linear = _counting_hydra
frames = []


def _prof(frame, event, arg):
    if event == "call":
        path = frame.f_code.co_filename
        if any(t in path for t in ("torch_xmlir", "hydrax", "flag_gems", "torch/nn/modules/linear")):
            frames.append(f"{path.split('site-packages/')[-1]}:{frame.f_lineno}:{frame.f_code.co_name}")


natural = torch.nn.functional.linear
result = {
    "scenario": SCENARIO,
    "env": {k: os.environ.get(k) for k in ("FORCE_NN_LINEAR", "XMLIR_USE_HYDRA_LINEAR")},
    "natural_entry": {"module": natural.__module__, "qualname": natural.__qualname__,
                      "file": inspect.getsourcefile(natural).split("site-packages/")[-1],
                      "is_torch._C._nn.linear": natural is torch._C._nn.linear,
                      "force_nn_linear": xlinear.force_nn_linear},
}

# ---- native reference (before any registration) ----
ref = torch.ops.aten.linear.default(x, w, b)
ref3 = torch.ops.aten.linear.default(x3, w3, None)
ref_g = grads(lambda a, bb, c: torch.ops.aten.linear.default(a, bb, c))
torch.cuda.synchronize()

if SCENARIO != "native":
    import flag_gems
    import flagos_op
    if SCENARIO.startswith("only"):
        flag_gems.only_enable(include=["linear"])
    else:
        flag_gems.enable()
    counter = lambda: flagos_op.status()["operators"].get("linear", {})  # noqa: E731
else:
    counter = lambda: {}  # noqa: E731



def _sync():
    try:
        torch.cuda.synchronize()
    except BaseException:  # noqa: BLE001 - a poisoned context must not hide the first error
        pass

def step(fn, label, call, reference):
    rec = {"step": label}
    try:
        before, hydra_before = counter().get("hits", 0), hydra["calls"]
        frames.clear()
        sys.setprofile(_prof)
        try:
            out = call()
        finally:
            sys.setprofile(None)
        torch.cuda.synchronize()
        rec.update(hit_delta=counter().get("hits", 0) - before, hydra_calls=hydra["calls"] - hydra_before,
                   output=err(out, reference), python_frames=list(frames[:8]))
    except BaseException as exc:  # noqa: BLE001
        _sync()
        rec["error"] = f"{type(exc).__name__}: {str(exc).strip().splitlines()[0][:400]}"
        rec["hit_delta"] = counter().get("hits", 0) - before
    return rec


result["entries"] = {}
for name, fn in ENTRIES.items():
    rec = [step(fn, "forward", lambda fn=fn: fn(x, w, b), ref)]
    if name != "nn.Linear":
        rec.append(step(fn, "3d-no-bias", lambda fn=fn: fn(x3, w3, None), ref3))
        try:
            before = counter().get("hits", 0)
            g = grads(fn)
            torch.cuda.synchronize()
            rec.append({"step": "grads", "hit_delta": counter().get("hits", 0) - before,
                        "grads": [err(gi, ri) for gi, ri in zip(g, ref_g)]})
        except BaseException as exc:  # noqa: BLE001
            _sync()
            rec.append({"step": "grads", "hit_delta": counter().get("hits", 0) - before,
                        "error": f"{type(exc).__name__}: {str(exc).strip().splitlines()[0][:400]}"})
    result["entries"][name] = rec
result["operator_status"] = {k: v for k, v in counter().items()
                             if k in ("state", "hits", "failures", "fallbacks", "offered", "consumed")}
print(json.dumps(result, ensure_ascii=False))
