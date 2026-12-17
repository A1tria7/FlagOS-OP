#!/usr/bin/env python3
"""Ascend 910 稠密组七入口探针（issue #72 前置取证, 2026-12-08）。

覆盖:
  - 安装版 schema / 环境快照（npu-smi、torch、torch_npu、CANN、FlagGems）;
  - 七个入口原生 aten 的 dtype/shape/非连续/梯度精度（CPU fp64 判卷）;
  - A1 实现（ops/<op>/kernel/ascend910.py）对原生的精度与同步计时;
  - 分发 key 口径: AutogradPrivateUse1 覆盖 grad/no_grad, PrivateUse1
    基键覆盖 inference_mode（双键注册的必要性）;
  - matmul 实际分发路径（mm/bmm/mv/dot 与 matmul 逐位对照）;
  - FlagGems 5.3.5 启用后七入口的落点/精度/计时;
  - gelu(tanh) 整数指数编译反例回放（CANN libdevice pow）与修复形态对照;
  - gelu none/tanh 前向 + 反向验收（fwd/bwd）。

用法::

  python3 probes/ascend910_dense_p0_probe.py            # 全量（隔离子进程）
  python3 probes/ascend910_dense_p0_probe.py --item env # 单项

输出: probes/out/ascend910_dense_p0_probe.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "probes" / "out" / "ascend910_dense_p0_probe.json"
DEVICE = os.environ.get("ASCEND_PROBE_DEVICE", "npu:0")
ITEMS = ["env", "schemas", "native", "a1", "dispatch", "matmul_route",
         "flaggems", "gelu_replay"]

_DTYPE = {"fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}


def _torch():
    import torch
    import torch_npu  # noqa: F401
    return torch


def _dtype(name: str):
    return getattr(_torch(), _DTYPE[name])


def _load_op_module(op: str, module: str = "kernel.ascend910"):
    path = ROOT / "ops" / op / Path(*module.split(".")).with_suffix(".py")
    spec = importlib.util.spec_from_file_location(f"_probe_{op}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rand(shape, dn, dev, seed):
    torch = _torch()
    g = torch.Generator().manual_seed(seed)
    if not isinstance(shape, (tuple, list)):
        shape = (shape,)
    return torch.randn(tuple(shape), generator=g).to(_dtype(dn)).to(dev)


def _cpu64(x):
    return x.detach().float().cpu().double()


def _absrel(got, ref):
    torch = _torch()
    g = got.detach().float().cpu().double()
    r = ref.detach().cpu()
    r = r if r.dtype == torch.float64 else r.float().double()
    if tuple(g.shape) != tuple(r.shape):
        return {"shape_mismatch": [list(g.shape), list(r.shape)]}
    d = (g - r).abs()
    scale = r.abs().max().clamp_min(1e-30)
    return {"max_abs": float(d.max()), "rel": float(d.max() / scale)}


def _bench(fn, dev, warmup=10, iters=30):
    torch = _torch()
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def _sync(dev):
    _torch().npu.synchronize()


# ── items ──────────────────────────────────────────────────────────────

def item_env():
    torch = _torch()
    import importlib.metadata as md
    import platform
    import subprocess

    def ver(n):
        try:
            return md.version(n)
        except Exception:  # noqa: BLE001
            return None

    smi = subprocess.run(["npu-smi", "info"], capture_output=True,
                         text=True, timeout=30).stdout
    head = [ln.strip(" +|") for ln in smi.splitlines()[:8] if ln.strip()]
    dev = torch.device(DEVICE)
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_npu": getattr(__import__("torch_npu"), "__version__", None),
        "triton": ver("triton") or __import__("triton").__version__,
        "flag_gems": ver("flag-gems") or ver("flag_gems")
        or getattr(__import__("flag_gems"), "__version__", None),
        "device": str(dev),
        "device_name": torch.npu.get_device_name(dev),
        "npu_smi_header": head,
        "env": {k: os.environ.get(k) for k in (
            "ASCEND_RT_VISIBLE_DEVICES", "TASK_QUEUE_ENABLE",
            "ASCEND_LAUNCH_BLOCKING")},
        "cann": os.environ.get("ASCEND_HOME_PATH")
        or "/usr/local/Ascend/ascend-toolkit/latest",
    }


def item_schemas():
    torch = _torch()
    names = {
        "linear": ("linear", "default"),
        "layer_norm": ("layer_norm", "default"),
        "native_layer_norm": ("native_layer_norm", "default"),
        "gelu": ("gelu", "default"),
        "matmul": ("matmul", "default"),
        "softmax_int": ("softmax", "int"),
        "_softmax": ("_softmax", "default"),
    }
    out = {}
    for tag, (op, overload) in names.items():
        fn = getattr(getattr(torch.ops.aten, op), overload)
        out[tag] = str(fn._schema)
    return out


def _grad_check(fn, inputs, grad_out, ref_fn, ref_inputs):
    torch = _torch()
    grads = torch.autograd.grad(fn(*inputs), inputs, grad_out)
    refs = torch.autograd.grad(ref_fn(*ref_inputs), ref_inputs,
                               _cpu64(grad_out).to(torch.float64))
    return [{k: v for k, v in _absrel(g, r).items()}
            for g, r in zip(grads, refs)]


def item_native():
    torch = _torch()
    dev = torch.device(DEVICE)
    out = {}

    # linear
    res = {}
    for dn in _DTYPE:
        x = _rand((4, 8, 65), dn, dev, 20261208).requires_grad_(True)
        w = _rand((32, 65), dn, dev, 20261209).requires_grad_(True)
        b = _rand((32,), dn, dev, 20261210).requires_grad_(True)
        g = _rand((4, 8, 32), dn, dev, 20261211)
        y = torch.ops.aten.linear(x, w, b)
        x0, w0, b0 = _cpu64(x), _cpu64(w), _cpu64(b)
        ref = x0 @ w0.t() + b0
        grads = torch.autograd.grad(y, (x, w, b), g)
        res[dn] = {
            "fwd": _absrel(y, ref),
            "gx": _absrel(grads[0], _cpu64(g) @ w0),
            "gw": _absrel(grads[1], _cpu64(g).reshape(-1, 32).t()
                          @ x0.reshape(-1, 65)),
            "gb": _absrel(grads[2], _cpu64(g).reshape(-1, 32).sum(0)),
        }
    out["linear"] = res

    # layer_norm 家族
    for opname, native in (("layer_norm", False), ("native_layer_norm", True)):
        res = {}
        for dn in _DTYPE:
            x = _rand((2, 4, 128), dn, dev, 20261212).requires_grad_(True)
            w = _rand((128,), dn, dev, 20261213).requires_grad_(True)
            b = _rand((128,), dn, dev, 20261214).requires_grad_(True)
            if native:
                y, mean, rstd = torch.ops.aten.native_layer_norm(
                    x, [128], w, b, 1e-5)
            else:
                y = torch.ops.aten.layer_norm(x, [128], w, b, 1e-5)
                mean = rstd = None
            x64 = _cpu64(x)
            mu = x64.mean(dim=-1, keepdim=True)
            var = (x64 - mu).pow(2).mean(dim=-1, keepdim=True)
            rs = 1.0 / torch.sqrt(var + 1e-5)
            ref = (x64 - mu) * rs * _cpu64(w) + _cpu64(b)
            g = _rand((2, 4, 128), dn, dev, 20261215)
            grads = torch.autograd.grad(y, (x, w, b), g)
            grad = _cpu64(g)
            yn = (x64 - mu) * rs
            gwn = grad * _cpu64(w)
            gx_ref = rs * (gwn - gwn.mean(-1, keepdim=True)
                           - yn * (gwn * yn).mean(-1, keepdim=True))
            entry = {"fwd": _absrel(y, ref),
                     "gx": _absrel(grads[0], gx_ref),
                     "gw": _absrel(grads[1], (grad * yn
                                              ).reshape(-1, 128).sum(0)),
                     "gb": _absrel(grads[2], grad.reshape(-1, 128).sum(0))}
            if native:
                entry["mean_dtype"] = str(mean.dtype)
                entry["rstd_dtype"] = str(rstd.dtype)
                entry["mean_shape"] = list(mean.shape)
                entry["mean_vs_ref"] = _absrel(mean, mu)
                entry["rstd_vs_ref"] = _absrel(rstd, rs)
            res[dn] = entry
        out[opname] = res

    # gelu
    res = {}
    for dn in _DTYPE:
        for approx in ("none", "tanh"):
            x = _rand((7, 1023), dn, dev, 20261216).requires_grad_(True)
            y = torch.ops.aten.gelu(x, approximate=approx)
            x64 = _cpu64(x).requires_grad_(True)
            if approx == "none":
                ref = (x64 * 0.5 * (1.0 + torch.erf(
                    x64 / (2 ** 0.5))))
            else:
                inner = (2.0 / torch.pi) ** 0.5 * (
                    x64 + 0.044715 * x64 ** 3)
                ref = 0.5 * x64 * (1.0 + torch.tanh(inner))
            (gref,) = torch.autograd.grad(ref, x64, torch.ones_like(ref))
            g = _rand((7, 1023), dn, dev, 20261217)
            (gx,) = torch.autograd.grad(y, (x,), g)
            res[f"{dn}/{approx}"] = {
                "fwd": _absrel(y, ref.detach()),
                "bwd": _absrel(gx, gref * _cpu64(g))}
    out["gelu"] = res

    # matmul
    res = {}
    cases = {
        "2d": ((64, 32), (32, 16)),
        "3d": ((4, 64, 32), (4, 32, 16)),
        "broadcast": ((2, 1, 4, 8), (3, 8, 16)),
        "1d_dot": ((32,), (32,)),
        "1d_mv": ((64, 32), (32,)),
        "vec_mat": ((32,), (32, 16)),
    }
    for tag, (ash, bsh) in cases.items():
        for dn in _DTYPE:
            a = _rand(ash, dn, dev, 20261218).requires_grad_(True)
            b = _rand(bsh, dn, dev, 20261219).requires_grad_(True)
            y = torch.ops.aten.matmul(a, b)
            ref = torch.matmul(_cpu64(a), _cpu64(b))
            g = _rand(tuple(y.shape), dn, dev, 20261220)
            grads = torch.autograd.grad(y, (a, b), g)
            a64 = _cpu64(a).requires_grad_(True)
            b64 = _cpu64(b).requires_grad_(True)
            expected = torch.autograd.grad(
                torch.matmul(a64, b64), (a64, b64), _cpu64(g))
            res[f"{tag}/{dn}"] = {
                "fwd": _absrel(y, ref),
                "ga": _absrel(grads[0], expected[0]),
                "gb": _absrel(grads[1], expected[1])}
    out["matmul"] = res

    # softmax 家族
    res = {}
    for dn in _DTYPE:
        x = _rand((8, 1000), dn, dev, 20261221).requires_grad_(True)
        y = torch.ops.aten.softmax.int(x, -1, None)
        x64 = _cpu64(x).requires_grad_(True)
        ref = torch.softmax(x64, -1)
        g = _rand((8, 1000), dn, dev, 20261222)
        (gx,) = torch.autograd.grad(y, (x,), g)
        (gref,) = torch.autograd.grad(
            torch.softmax(x64, -1), (x64,), _cpu64(g))
        r = {"fwd": _absrel(y, ref), "bwd": _absrel(gx, gref)}
        if dn in ("fp16", "bf16"):
            yh = torch.ops.aten._softmax(x.detach(), -1, True)
            r["_softmax_h2f_dtype"] = str(yh.dtype)
            r["_softmax_h2f"] = _absrel(
                yh, torch.softmax(x64.detach(), -1))
            yp = torch.ops.aten._softmax(x.detach(), -1, False)
            r["_softmax_plain"] = _absrel(
                yp, torch.softmax(x64.detach(), -1).to(torch.float64))
        res[dn] = r
    out["softmax"] = res
    return out


def item_a1():
    """A1 实现 vs 原生精度 + 同步计时（每入口逐 dtype）。"""
    torch = _torch()
    dev = torch.device(DEVICE)
    out = {}
    cases = {
        "linear": (lambda x, w: (x, w), lambda m, x, w: (m.linear_ppu(x, w),)),
        "layer_norm": (lambda x: (x,), lambda m, x: (m.layer_norm_ppu(
            x, [x.shape[-1]], None, None),)),
        "native_layer_norm": (lambda x: (x,), lambda m, x: (
            m.native_layer_norm_ppu(x, [x.shape[-1]], None, None, 1e-5)[0],)),
        "gelu": (lambda x: (x,), lambda m, x: (m.gelu_ppu(x, "tanh"),)),
        "softmax": (lambda x: (x,), lambda m, x: (m.softmax_ppu(x, -1),)),
        "_softmax": (lambda x: (x,), lambda m, x: (
            m._softmax_ppu(x, -1, False),)),
    }
    for op, (mk, call) in cases.items():
        mod = _load_op_module(op)
        res = {}
        for dn in _DTYPE:
            if op == "linear":
                x = _rand((1024, 4096), dn, dev, 20261230)
                w = _rand((4096, 4096), dn, dev, 20261231)
                args = (x, w)
                native_fn = lambda: torch.ops.aten.linear(x, w)
            else:
                x = _rand((1024, 1024), dn, dev, 20261230)
                args = (x,)
                native_fn = {
                    "layer_norm": lambda: torch.ops.aten.layer_norm(
                        x, [1024], None, None, 1e-5),
                    "native_layer_norm": lambda:
                        torch.ops.aten.native_layer_norm(
                            x, [1024], None, None, 1e-5)[0],
                    "gelu": lambda: torch.ops.aten.gelu(
                        x, approximate="tanh"),
                    "softmax": lambda: torch.ops.aten.softmax.int(
                        x, -1, None),
                    "_softmax": lambda: torch.ops.aten._softmax(
                        x, -1, False),
                }[op]
            got = call(mod, *args)[0]
            res[dn] = {
                "a1_vs_native": _absrel(got, native_fn()),
                "a1_ms": round(_bench(lambda: call(mod, *args)[0], dev), 4),
                "native_ms": round(_bench(native_fn, dev), 4),
            }
        out[op] = res

    # matmul（借用 linear 模块的同式分解, 2D/广播）
    mod = _load_op_module("matmul")
    res = {}
    for tag, ash, bsh in (("2d", (2048, 2048), (2048, 2048)),
                          ("broadcast", (2, 8, 512, 512),
                           (1, 8, 512, 512))):
        for dn in ("fp16", "fp32"):
            a = _rand(ash, dn, dev, 20261232)
            b = _rand(bsh, dn, dev, 20261233)
            native = torch.ops.aten.matmul(a, b)
            res[f"{tag}/{dn}"] = {
                "a1_vs_native": _absrel(mod.matmul_ppu(a, b), native),
                "a1_ms": round(_bench(lambda: mod.matmul_ppu(a, b), dev), 4),
                "native_ms": round(
                    _bench(lambda: torch.ops.aten.matmul(a, b), dev), 4),
            }
    out["matmul"] = res
    return out


def item_dispatch():
    """A1 双键口径: 以 aten::linear 实际实现演示三上下文命中。

    每组 key 在独立子进程中测量（同进程重复注册同名 key 会互相覆盖）。
    实现内部调用 addmm/mm（不同算子名），无同键递归；Autograd 键注册
    时由实现自身的内层 GEMM 建立梯度（与本仓 register 层同式）。
    """
    child = r"""
import json, sys, torch, torch_npu
sys.path.insert(0, sys.argv[2])
from common.ascend_dense import linear as a1_linear
keys = sys.argv[1].split(",")
hits = {k: 0 for k in keys}
libs = []
for key in keys:
    lib = torch.library.Library("aten", "IMPL")
    def make(key=key):
        def fn(self, weight, bias=None):
            hits[key] += 1
            return a1_linear(self, weight, bias)
        return fn
    try:
        lib.impl("linear", make(), key)
        libs.append(lib)
    except Exception as e:
        hits[key] = "register-failed: " + str(e)[:120]
x = torch.randn(64, 128, device="npu:0", requires_grad=True)
w = torch.randn(256, 128, device="npu:0")
note = {"keys": keys}
try:
    y = torch.ops.aten.linear(x, w)
    note["grad_hits"] = dict(hits)
    y.sum().backward()
    note["grad_finite"] = bool(torch.isfinite(x.grad).all())
    note["output_requires_grad"] = bool(y.requires_grad)
    for k in hits: hits[k] = 0
    with torch.no_grad():
        torch.ops.aten.linear(x.detach(), w)
    note["no_grad_hits"] = dict(hits)
    for k in hits: hits[k] = 0
    with torch.inference_mode():
        torch.ops.aten.linear(x.detach(), w)
    note["inference_hits"] = dict(hits)
except Exception as e:
    note["error"] = type(e).__name__ + ": " + str(e)[:200]
print("DISPATCH_JSON " + json.dumps(note))
"""
    out = {}
    for keys in (("AutogradPrivateUse1",), ("PrivateUse1",),
                 ("AutogradPrivateUse1", "PrivateUse1")):
        proc = subprocess.run(
            [sys.executable, "-c", child, ",".join(keys), str(ROOT)],
            capture_output=True, text=True, timeout=300)
        line = [ln for ln in proc.stdout.splitlines()
                if ln.startswith("DISPATCH_JSON ")]
        rec = json.loads(line[-1][len("DISPATCH_JSON "):]) if line else {
            "error": (proc.stderr or proc.stdout)[-600:]}
        rec["rc"] = proc.returncode
        out["+".join(keys)] = rec
    return out


def item_matmul_route():
    torch = _torch()
    dev = torch.device(DEVICE)
    out = {}
    for dn in ("fp16", "bf16", "fp32"):
        a = _rand((4, 8, 32), dn, dev, 20261240)
        b = _rand((4, 32, 16), dn, dev, 20261241)
        y = torch.ops.aten.matmul(a, b)
        ymm = torch.ops.aten.bmm(a, b)
        out[f"bmm/{dn}"] = {
            "matmul_vs_bmm_bitwise": bool(torch.equal(y, ymm)),
            "matmul_vs_bmm": _absrel(y, ymm)}
        a2 = _rand((64, 32), dn, dev, 20261242)
        b2 = _rand((32, 16), dn, dev, 20261243)
        out[f"mm/{dn}"] = {
            "matmul_vs_mm_bitwise": bool(torch.equal(
                torch.ops.aten.matmul(a2, b2), torch.ops.aten.mm(a2, b2)))}
    a = _rand((64, 32), "fp16", dev, 20261244)
    v = _rand((32,), "fp16", dev, 20261245)
    out["mv"] = {"matmul_vs_mv_bitwise": bool(torch.equal(
        torch.ops.aten.matmul(a, v), torch.ops.aten.mv(a, v)))}
    v2 = _rand((32,), "fp16", dev, 20261246)
    out["dot"] = {"matmul_vs_dot_bitwise": bool(torch.equal(
        torch.ops.aten.matmul(v2, v2), torch.ops.aten.dot(v2, v2)))}
    return out


def item_flaggems():
    torch = _torch()
    import flag_gems
    dev = torch.device(DEVICE)
    flag_gems.enable()
    x = _rand((1024, 1024), "fp16", dev, 20261250)
    w = _rand((1024, 1024), "fp16", dev, 1)
    out = {"enabled": True, "ops": {}}
    entries = {
        "linear": lambda: torch.nn.functional.linear(x, w),
        "layer_norm": lambda: torch.nn.functional.layer_norm(x, [1024]),
        "native_layer_norm": lambda: torch.ops.aten.native_layer_norm(
            x, [1024], None, None, 1e-5)[0],
        "gelu_none": lambda: torch.nn.functional.gelu(x),
        "gelu_tanh": lambda: torch.nn.functional.gelu(
            x, approximate="tanh"),
        "softmax": lambda: torch.softmax(x, -1),
        "_softmax": lambda: torch.ops.aten._softmax(x, -1, True),
        "matmul": lambda: torch.matmul(x, x),
    }
    native = {
        "linear": torch.nn.functional.linear(x.float(), w.float()
                                             ).to(x.dtype),
        "layer_norm": torch.nn.functional.layer_norm(x.float(), [1024]
                                                     ).to(x.dtype),
        "native_layer_norm": torch.nn.functional.layer_norm(
            x.float(), [1024]).to(x.dtype),
        "gelu_none": torch.nn.functional.gelu(x.float()).to(x.dtype),
        "gelu_tanh": torch.nn.functional.gelu(
            x.float(), approximate="tanh").to(x.dtype),
        "softmax": torch.softmax(x.float(), -1).to(x.dtype),
        "_softmax": torch.softmax(x.float(), -1),
        "matmul": torch.matmul(x.float(), x.float()).to(x.dtype),
    }
    for name, fn in entries.items():
        try:
            y = fn()
            out["ops"][name] = {
                "ok": True,
                "vs_cpu64_native": _absrel(y, _cpu64(native[name])),
                "ms": round(_bench(fn, dev), 4),
            }
        except Exception as e:  # noqa: BLE001
            out["ops"][name] = {"ok": False,
                                "error": f"{type(e).__name__}: {str(e)[:200]}"}
    return out


def item_gelu_replay():
    """整数指数 vs float 指数 CANN libdevice pow 编译回放 + gelu 验收。"""
    torch = _torch()
    dev = torch.device(DEVICE)
    script = Path("/tmp/flagos_ascend_pow_replay.py")
    script.write_text('''
import torch, torch_npu, triton, triton.language as tl
from flag_gems.utils import tl_extra_shim

@triton.jit
def k_int(x_ptr, o_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs)
    y = tl_extra_shim.pow(x, 2)
    tl.store(o_ptr + offs, y)

@triton.jit
def k_float(x_ptr, o_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs)
    y = tl_extra_shim.pow(x, 2.0)
    tl.store(o_ptr + offs, y)

x = torch.rand(8, device="npu:0")
for name, k in (("int_exponent", k_int), ("float_exponent", k_float)):
    o = torch.empty_like(x)
    try:
        k[(1,)](x, o, N=8)
        torch.npu.synchronize()
        print(name, "OK", bool(torch.allclose(o, x * x)))
    except Exception as e:
        print(name, "ERR", type(e).__name__, str(e).splitlines()[-1][:200])
''')
    proc = subprocess.run([sys.executable, str(script)], capture_output=True,
                          text=True, timeout=300)
    out = {"compile_replay": [ln for ln in proc.stdout.splitlines()
                              if ln.startswith(("int_exponent",
                                                "float_exponent"))],
           "returncode": proc.returncode,
           "stderr_tail": proc.stderr.splitlines()[-2:]}

    # 修复后 gelu 验收（FlagGems 5.3.5 已含 wt-2026-09-10 fix）
    import flag_gems
    from flag_gems.ops.gelu import gelu as fg_gelu
    from flag_gems.ops.gelu import gelu_backward as fg_bwd
    res = {}
    for dn in _DTYPE:
        for approx in ("none", "tanh"):
            x = _rand((7, 4097), dn, dev, 20261260)
            y = fg_gelu(x, approximate=approx)
            x64 = _cpu64(x)
            xr = x64.clone().requires_grad_(True)
            if approx == "none":
                ref_y = 0.5 * xr * (1.0 + torch.erf(
                    xr / (2 ** 0.5)))
            else:
                inner = (2.0 / torch.pi) ** 0.5 * (
                    xr + 0.044715 * xr ** 3)
                ref_y = 0.5 * xr * (1.0 + torch.tanh(inner))
            g = torch.ones_like(y)
            dy = fg_bwd(g, x, approximate=approx)
            (ref_g,) = torch.autograd.grad(ref_y, xr, torch.ones_like(ref_y))
            res[f"{dn}/{approx}"] = {
                "fwd": _absrel(y, ref_y.detach()),
                "bwd": _absrel(dy, ref_g)}
    out["flaggems_gelu_accept"] = res
    out["flag_gems_version"] = getattr(flag_gems, "__version__", None)
    return out


ITEM_FUNCS = {
    "env": item_env,
    "schemas": item_schemas,
    "native": item_native,
    "a1": item_a1,
    "dispatch": item_dispatch,
    "matmul_route": item_matmul_route,
    "flaggems": item_flaggems,
    "gelu_replay": item_gelu_replay,
}


def _run_item(name: str):
    return ITEM_FUNCS[name]()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--item", choices=ITEMS, default=None)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child or args.item:
        name = args.item
        try:
            result = _run_item(name)
            print("PROBE_JSON " + json.dumps(
                {"item": name, "result": result}, ensure_ascii=False))
            return 0
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            print("PROBE_JSON " + json.dumps(
                {"item": name, "error": traceback.format_exc()[-1200:]},
                ensure_ascii=False))
            return 1

    payload = {
        "schema": 1,
        "op": "ascend910-dense-p0",
        "issues": [72],
        "device": DEVICE,
        "collected_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT,
            capture_output=True, text=True).stdout.strip(),
        "items": {},
    }
    failed = 0
    for name in ITEMS:
        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--item", name],
            cwd=ROOT, capture_output=True, text=True, timeout=1800)
        line = [ln for ln in proc.stdout.splitlines()
                if ln.startswith("PROBE_JSON ")]
        if line:
            rec = json.loads(line[-1][len("PROBE_JSON "):])
        else:
            rec = {"item": name,
                   "error": (proc.stderr or proc.stdout)[-1500:]}
        rec["rc"] = proc.returncode
        rec["elapsed_s"] = round(time.time() - t0, 1)
        payload["items"][name] = rec
        if proc.returncode != 0:
            failed += 1
        print(f"[{name}] rc={proc.returncode} {rec['elapsed_s']}s")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"saved -> {out} (failed items: {failed})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
