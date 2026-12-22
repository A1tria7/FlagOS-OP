"""Diagnostic only: sample the gelu backward fp32 error exactly as the candidate
kernel test computes it (unseeded randn on device), without modifying the kit."""
import importlib.util
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
K = int(sys.argv[2])
sys.path.insert(0, str(root))
from common.device import load_profile  # noqa: E402

profile_name = "ascend910-c2-vllm"
selected = load_profile(profile_name)
path = root / "ops/gelu/test/kernel_level.py"
sys.path.insert(0, str(path.parents[1]))
spec = importlib.util.spec_from_file_location("_profile", path.parents[1] / "_profile.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["_profile"] = mod
spec.loader.exec_module(mod)
profile = mod.load_profile("ascend910")
profile.torch_device = selected.torch_device

sys.path.insert(0, str(path.parents[1]))
sys.path.insert(0, str(root))
from reference import gelu_backward_reference  # noqa: E402
from kernel import platform as _platform  # noqa: E402

backward = _platform.get_backend(profile.name).gelu_backward_triton

import torch  # noqa: E402

dev = profile.torch_device
TOL = 1e-5
report = {"profile": profile_name, "device": dev, "profile_name_field": profile.name,
          "torch": str(torch.__version__), "tol_fp32": TOL, "K": K, "cases": {}}
for mode in ("none", "tanh"):
    errs = []
    for _ in range(K):
        x = (torch.randn(64, 3072, dtype=torch.float32, device=dev) * 2).to(torch.float32)
        g = (torch.randn(64, 3072, dtype=torch.float32, device=dev)).to(torch.float32)
        dx = backward(g, x, mode)
        dx_ref = gelu_backward_reference(g, x, mode)
        errs.append((dx.float() - dx_ref.float()).abs().max().item())
    over = [e for e in errs if not e < TOL]
    report["cases"][mode] = {
        "fail_count": len(over), "fail_rate": len(over) / K,
        "min": min(errs), "median": statistics.median(errs),
        "max": max(errs),
        "first12": [round(e, 12) for e in errs[:12]],
    }
print(json.dumps(report, indent=1))
