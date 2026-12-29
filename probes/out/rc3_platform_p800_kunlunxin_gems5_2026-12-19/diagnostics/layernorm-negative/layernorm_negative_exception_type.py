"""Diagnostic for issue #88 (p800-kunlunxin-gems5 source regression): exception type of the
layer_norm / native_layer_norm negative cases.

The candidate kernel tests (ops/{layer_norm,native_layer_norm}/test/kernel_level.py, step 1c)
expect `RuntimeError` when a bad normalized_shape is rejected, which is the stock ATen
contract. This script calls the *native* vendor operators directly (no FlagOS-OP code) on
CPU and on the accelerator, records the exception type, then calls the candidate kernel
function once to show what propagates. One factor is varied at a time; nothing is patched.

Usage: layernorm_negative_exception_type.py <candidate source root> [device]
"""
import importlib.util
import sys
from pathlib import Path

import torch
import torch_xmlir  # noqa: F401  vendor extension first

root = Path(sys.argv[1]).resolve()
device = sys.argv[2] if len(sys.argv) > 2 else "cuda:0"


def outcome(label, fn):
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001 - the exception type is the observation
        print(f"{label:62s} -> {type(exc).__name__}: {str(exc).splitlines()[0][:150]}")
        return type(exc).__name__
    print(f"{label:62s} -> no exception")
    return None


print("torch", torch.__version__, "| device", device, "| device_count", torch.cuda.device_count())
x_cpu = torch.randn(2, 3, dtype=torch.float32)
x_dev = x_cpu.to(device)
w4_dev = torch.randn(4, device=device)
results = {}

print("\n[1] stock ATen contract on CPU (reference behaviour)")
results["cpu_layer_norm_bad_shape"] = outcome(
    "cpu  aten::layer_norm(x[2,3], normalized_shape=[2])",
    lambda: torch.ops.aten.layer_norm.default(x_cpu, [2], None, None, 1e-5, False))
results["cpu_layer_norm_bad_weight"] = outcome(
    "cpu  aten::layer_norm(x[2,3], [3], weight[4])",
    lambda: torch.ops.aten.layer_norm.default(x_cpu, [3], torch.randn(4), None, 1e-5, False))
results["cpu_native_layer_norm_bad_shape"] = outcome(
    "cpu  aten::native_layer_norm(x[2,3], [2])",
    lambda: torch.ops.aten.native_layer_norm.default(x_cpu, [2], None, None, 1e-5))

print(f"\n[2] native vendor operators on {device} (no FlagOS-OP code involved)")
results["dev_layer_norm_bad_shape"] = outcome(
    f"{device}  aten::layer_norm(x[2,3], [2])",
    lambda: torch.ops.aten.layer_norm.default(x_dev, [2], None, None, 1e-5, False))
results["dev_layer_norm_bad_weight"] = outcome(
    f"{device}  aten::layer_norm(x[2,3], [3], weight[4])",
    lambda: torch.ops.aten.layer_norm.default(x_dev, [3], w4_dev, None, 1e-5, False))
results["dev_native_layer_norm_bad_shape"] = outcome(
    f"{device}  aten::native_layer_norm(x[2,3], [2])",
    lambda: torch.ops.aten.native_layer_norm.default(x_dev, [2], None, None, 1e-5))
results["dev_native_layer_norm_bad_weight"] = outcome(
    f"{device}  aten::native_layer_norm(x[2,3], [3], weight[4])",
    lambda: torch.ops.aten.native_layer_norm.default(x_dev, [3], w4_dev, None, 1e-5))

print("\n[3] candidate kernel function from the fixed RC3 source (pure redispatch to native)")
for op in ("layer_norm", "native_layer_norm"):
    path = root / "ops" / op / "kernel" / "p800_kunlunxin.py"
    spec = importlib.util.spec_from_file_location(f"cand_{op}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, op)
    results[f"cand_{op}_bad_shape"] = outcome(
        f"{device}  candidate {op}(x[2,3], [2])", lambda fn=fn: fn(x_dev, (2,), None, None, 1e-5))
    results[f"cand_{op}_bad_weight"] = outcome(
        f"{device}  candidate {op}(x[2,3], (3,), weight[4])",
        lambda fn=fn: fn(x_dev, (3,), w4_dev, None, 1e-5))

print("\n[summary] exception types")
for key, value in results.items():
    print(f"  {key:40s} {value}")
expected = {"cpu_layer_norm_bad_shape": "RuntimeError", "cpu_layer_norm_bad_weight": "RuntimeError",
            "cpu_native_layer_norm_bad_shape": "RuntimeError"}
print("stock contract reproduced on CPU:", all(results[k] == v for k, v in expected.items()))
print("vendor device raises RuntimeError for the bad shape:",
      results["dev_layer_norm_bad_shape"] == "RuntimeError" and results["dev_native_layer_norm_bad_shape"] == "RuntimeError")
