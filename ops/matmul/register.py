"""A1 registration of aten::matmul for the supported device backends."""
from __future__ import annotations

import json
import os

import torch

if __package__:
    from .kernel import backends
    from .kernel._shape import _matmul_route, matmul_backward
    from .kernel.torch_level import matmul_backward_torch, matmul_torch
else:
    from kernel import backends
    from kernel._shape import _matmul_route, matmul_backward
    from kernel.torch_level import matmul_backward_torch, matmul_torch

CALL_COUNT = {"matmul": 0}
_COUNT_BASE = os.environ.get("A1_MATMUL_COUNT_FILE")
COUNT_FILE = f"{_COUNT_BASE}.{os.getpid()}" if _COUNT_BASE else None

_LIB = None


def _bump() -> None:
    CALL_COUNT["matmul"] = CALL_COUNT.get("matmul", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE) as f:
                counts = json.load(f)
        except (OSError, ValueError):
            pass
        counts["matmul"] = counts.get("matmul", 0) + 1
        with open(COUNT_FILE, "w") as f:
            json.dump(counts, f)


def _backend_for(dispatch_key: str, platform=None):
    if platform is not None:
        return backends.backend_name(platform)
    detected = backends.detect_platform()
    if detected is not None:
        return backends.backend_name(detected)
    raise RuntimeError(f"no matmul backend for {dispatch_key!r}; supply a supported platform")


def _probe_ok(backend: str) -> bool:
    return backends.probe_ok(backend)


def dispatch_key_for_profile(profile) -> str:
    return "AutogradCUDA" if profile.vendor == "kunlunxin" else profile.dispatch_key


def inference_key_for_backend(name):
    return {
        "ascend910": "PrivateUse1",
        "p800_kunlunxin": "CUDA",
        "mlu590": "PrivateUse1",
        "biren": "PrivateUse1",
    }.get(name)


def _matmul_backward(g, a, b, need_a, need_b):
    return matmul_backward(a, b, g, torch.matmul, need_a, need_b)


def _ppu_backward(a, b, g, need_a, need_b):
    return _matmul_backward(g, a, b, need_a, need_b)


class _MatmulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, forward, backward):
        ctx.save_for_backward(a, b)
        ctx.backward_impl = backward
        return forward(a, b)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        if torch.is_grad_enabled() and ctx.backward_impl is not _ppu_backward:
            raise RuntimeError("matmul A1 does not support higher-order gradients")
        with torch.no_grad():
            da, db = ctx.backward_impl(a, b, g, *ctx.needs_input_grad[:2])
        return da, db, None, None


def _apply(a, b, forward, backward):
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        return _MatmulFn.apply(a, b, forward, backward)
    return forward(a, b)


def matmul_direct_aten(self, other):
    """Original PPU CUDA direct entry, used for C2 and legacy callers."""
    _bump()
    return backends.load_backend("thead_ppu").matmul_ppu_direct(self, other)


def matmul_aten(self, other):
    """Original PPU AutogradCUDA entry."""
    _bump()
    return _apply(self, other, backends.load_backend("thead_ppu").matmul_ppu,
                  _ppu_backward)


def _implementation(dispatch_key, name, impl):
    if impl == "backend":
        impl = "torch" if name is None else None
    if dispatch_key == "AutogradCPU" and name is None:
        if impl == "triton":
            backends.load_backend("p800_kunlunxin")
        if impl != "torch":
            raise ValueError("AutogradCPU requires the torch composition")
        return matmul_torch, matmul_backward_torch, None
    if dispatch_key not in (
        "AutogradCUDA", "CUDA", "AutogradPrivateUse1", "PrivateUse1",
    ):
        raise ValueError(f"unsupported matmul dispatch key {dispatch_key!r}")
    if not _probe_ok(name):
        raise RuntimeError(f"register_a1 requires a usable {name} stack")
    module = backends.load_backend(name)
    if name == "thead_ppu":
        if impl not in (None, "native"):
            raise ValueError("thead-ppu supports the native implementation")
        if dispatch_key == "CUDA":
            return module.matmul_ppu_direct, None, None
        return module.matmul_ppu, _ppu_backward, None
    if name == "ascend910":
        if impl not in (None, "native"):
            raise ValueError("ascend910 supports the native composition")
        if dispatch_key == "PrivateUse1":
            return module.matmul_ascend_direct, None, module.supports
        return module.matmul_ascend, module.matmul_backward_ascend, module.supports
    if name == "p800_kunlunxin":
        if dispatch_key not in ("AutogradCUDA", "CUDA"):
            raise ValueError(f"P800 does not support dispatch key {dispatch_key!r}")
        if impl in (None, "triton"):
            return module.matmul_p800, module.matmul_backward_p800, module.supports
        if impl == "native":
            return _matmul_route, None, None
        if impl == "torch":
            return matmul_torch, matmul_backward_torch, module.supports
        raise ValueError(f"unsupported P800 matmul implementation {impl!r}")
    if name == "mlu590":
        if impl in (None, "triton"):
            return module.matmul_mlu, module.matmul_backward_mlu, module.supports
        if impl == "native":
            return _matmul_route, None, None
        if impl == "torch":
            return matmul_torch, matmul_backward_torch, module.supports
        raise ValueError(f"unsupported MLU matmul implementation {impl!r}")
    if name == "biren":
        # PR #58 used backend="torch" for the SUPA composition.
        if impl not in (None, "native", "torch"):
            raise ValueError("biren supports the vendor-native implementation")
        return module.matmul_biren, module.matmul_backward_biren, module.supports
    raise ValueError(f"unsupported matmul backend {name!r}")


def direct_implementation(profile, impl=None):
    """Return ``(forward, backward, supports)`` for direct platform tests."""
    if profile.vendor == "cpu":
        return _implementation("AutogradCPU", None, impl or "torch")
    name = backends.backend_name(profile.name)
    if not _probe_ok(name):
        raise RuntimeError(f"direct implementation requires a usable {name} stack")
    return _implementation(dispatch_key_for_profile(profile), name, impl)


def _trace_call(path, key, implementation, forward, a, b):
    """Record a successful inference operation with its actual model frame."""
    import time
    import traceback

    with open(path.replace("{pid}", str(os.getpid())), "a", encoding="utf-8") as log:
        is_biren = forward.__name__ == "matmul_biren"
        record = {
            "pid": os.getpid(), "op": "aten::matmul", "dispatch_key": key,
            "backend": implementation,
            "inference": torch.is_inference_mode_enabled(),
            "inputs": [{"shape": list(t.shape), "stride": list(t.stride()),
                        "dtype": str(t.dtype), "device": str(t.device)} for t in (a, b)],
            "stack": [{"file": f.filename, "function": f.name}
                      for f in traceback.extract_stack(limit=96 if is_biren else 32)[:-1]],
            "started_at": time.time(),
        }
        if is_biren:
            record["implementation"] = forward.__module__ + "." + forward.__name__
        result = forward(a, b, trace=record) if is_biren else forward(a, b)
        record["finished_at"] = time.time()
        record["output_shape"] = list(result.shape)
        log.write(json.dumps(record) + "\n")
    return result


def register_a1(dispatch_key: str = "AutogradCUDA",
                counter: dict | None = None, platform=None, *,
                impl: str | None = None, backend: str | None = None,
                hit_log: str | None = None, hit_marker: str | None = None,
                include_inference: bool = True,
                ) -> torch.library.Library:
    """Register an explicit platform/implementation and retain its Library."""
    if impl is not None and backend is not None and impl != backend:
        raise ValueError("conflicting matmul impl and legacy backend")
    chosen = impl or backend
    name = None if dispatch_key == "AutogradCPU" and platform is None else _backend_for(
        dispatch_key, platform)
    if name == "biren" and chosen in (None, "backend", "torch"):
        chosen = "native"
    count_legacy = counter is not None and (backend is not None or "forward" in counter)
    trace_file = os.environ.get("MATMUL_A1_TRACE_FILE")
    trace_marker = os.environ.get("MATMUL_A1_TRACE_MARKER")

    def make_impl(key):
        # Ascend's base key is direct. The autograd key needs its own VJP.
        forward, backward, supports = _implementation(key, name, chosen)

        def aten_impl(self, other):
            _bump()
            if counter is not None:
                hits = counter.get("n", counter.get("forward", 0)) + 1
                counter["n"] = hits
                if count_legacy:
                    dict.__setitem__(counter, "forward", hits)
            if supports is not None and not supports(self, other):
                return _matmul_route(self, other)
            if hit_log and (hit_marker is None or os.path.exists(hit_marker)):
                with open(hit_log, "a", encoding="utf-8") as log:
                    log.write(f"{os.getpid()} {tuple(self.shape)} {tuple(other.shape)}\n")
            trace_inference = (
                backward is None or not torch.is_grad_enabled()
                or not (self.requires_grad or other.requires_grad)
            )
            if (trace_file and trace_inference
                    and (trace_marker is None or os.path.exists(trace_marker))):
                default_impl = {
                    "ascend910": "native",
                    "thead_ppu": "native",
                    "p800_kunlunxin": "triton",
                    "mlu590": "triton",
                    "biren": "native",
                }[name]
                return _trace_call(trace_file, key,
                                   chosen or default_impl,
                                   forward, self, other)
            if key == "CUDA" or backward is None:
                return forward(self, other)
            return _apply(self, other, forward, backward)
        return aten_impl

    global _LIB
    lib = torch.library.Library("aten", "IMPL")
    try:
        keys = [dispatch_key]
        inference_key = inference_key_for_backend(name)
        if include_inference and name == "ascend910" and dispatch_key == "PrivateUse1":
            keys.append("AutogradPrivateUse1")
        elif (include_inference and inference_key
              and dispatch_key in ("AutogradCUDA", "AutogradPrivateUse1")):
            keys.append(inference_key)
        for key in keys:
            lib.impl("matmul", make_impl(key), key)
    except Exception as exc:
        if name == "biren" and trace_file:
            # The public bootstrap tolerates failed optional operators.
            import sys
            print(f"Matmul A1 registration failed: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
        lib._destroy()
        raise
    _LIB = lib
    return lib


register = register_a1
