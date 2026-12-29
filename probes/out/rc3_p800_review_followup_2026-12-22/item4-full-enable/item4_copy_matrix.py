"""Diagnostic for issue #88 item 4 (full flag_gems.enable() breaks non-contiguous copies on P800).

One process per (variant, mode, op): a CUDA 'invalid device function' poisons the context, so
ops are never combined. The same fp32 input w[32,16] (the verify consumer's embedding weight
formula) is used everywhere; results are compared with a CPU oracle.

Usage: item4_copy_matrix.py <variant-dir|site> <native|enable> <op|all>
  variant-dir: a directory containing an independent copy of the flag_gems package that is
               put first on sys.path; 'site' = the installed FlagGems.
"""
import json
import math
import sys

variant, mode, op = sys.argv[1], sys.argv[2], sys.argv[3]
if variant != "site":
    sys.path.insert(0, variant)

import torch  # noqa: E402
import torch_xmlir  # noqa: F401  vendor extension first

torch.cuda.set_device(0)
values = [math.sin(i * .37 + .19) * .1 for i in range(32 * 16)]
w_cpu = torch.tensor(values, dtype=torch.float64).reshape(32, 16)
w = w_cpu.float().cuda()
result = {"variant": variant, "mode": mode, "op": op}


def reference(name):
    if name == "transpose_contiguous":
        return w_cpu.t().contiguous()
    if name == "copy_contiguous_src":
        return w_cpu.clone()
    if name == "copy_noncontiguous_src":
        return w_cpu.t().contiguous()
    if name == "strided_slice_contiguous":
        return w_cpu[::2].contiguous()
    if name == "expand_contiguous":
        return w_cpu.unsqueeze(0).expand(3, 32, 16).contiguous()


def run(name):
    if name == "transpose_contiguous":
        return w.t().contiguous()
    if name == "copy_contiguous_src":
        y = torch.empty_like(w)
        y.copy_(w)
        return y
    if name == "copy_noncontiguous_src":
        y = torch.empty(16, 32, device=w.device)
        y.copy_(w.t())
        return y
    if name == "strided_slice_contiguous":
        return w[::2].contiguous()
    if name == "expand_contiguous":
        return w.unsqueeze(0).expand(3, 32, 16).contiguous()


OPS = ["transpose_contiguous", "copy_contiguous_src", "copy_noncontiguous_src",
       "strided_slice_contiguous", "expand_contiguous"]

if mode == "enable":
    import flag_gems
    flag_gems.enable()
    import importlib
    copy_module = importlib.import_module("flag_gems.runtime.backend._kunlunxin.ops.copy")
    result["flag_gems"] = {"version": getattr(flag_gems, "__version__", None), "file": flag_gems.__file__,
                           "copy_py": copy_module.__file__}

out = {}
for name in OPS if op == "all" else [op]:
    rec = {}
    try:
        y = run(name)
        torch.cuda.synchronize()
        rec.update(ok=True, max_abs_err=float((y.double().cpu() - reference(name)).abs().max()),
                   shape=list(y.shape), contiguous=bool(y.is_contiguous()))
    except BaseException as exc:  # noqa: BLE001
        rec.update(ok=False, error=f"{type(exc).__name__}: {str(exc).strip().splitlines()[0][:160]}")
    out[name] = rec
result["results"] = out
result["torch"] = torch.__version__
result["xmlir"] = dict(getattr(__import__("torch_xmlir"), "__version__", {}) or {})
print("ITEM4_RESULT=" + json.dumps(result, ensure_ascii=False))
