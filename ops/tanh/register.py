"""路线 A1：将 tanh 注册到 ``aten::tanh``。"""
from __future__ import annotations

import json
import os

import torch

# wt-2026-12-13-fix
# wt <liyanze1560495@hotmail.com>

CALL_COUNT = {"tanh": 0}
_COUNT_BASE = os.environ.get("A1_TANH_COUNT_FILE")
COUNT_FILE = f"{_COUNT_BASE}.{os.getpid()}" if _COUNT_BASE else None
_LIBS: dict[str, torch.library.Library] = {}
_REGISTERED_KEYS: tuple[str, ...] = ()
_ACTIVE_IMPL = "native"
_COUNTERS = []
_SUPPORTED_PLATFORMS = {
    "kunlunxin", "p800-kunlunxin", "p800-kunlunxin-gems5",
}


def _load_forward(name: str):
    try:
        from .kernel.triton_level import tanh_flaggems, tanh_native
    except ImportError:
        from kernel.triton_level import tanh_flaggems, tanh_native
    implementations = {"native": tanh_native, "flaggems": tanh_flaggems,
                       "triton": tanh_flaggems}
    try:
        return implementations[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown tanh impl={name!r}; supported: "
            f"{sorted(implementations)}") from exc


def _load_backward():
    try:
        from .kernel.triton_level import tanh_backward_flaggems
    except ImportError:
        from kernel.triton_level import tanh_backward_flaggems
    return tanh_backward_flaggems


def _bump() -> None:
    CALL_COUNT["tanh"] = CALL_COUNT.get("tanh", 0) + 1
    for counter in _COUNTERS:
        counter["n"] = counter.get("n", 0) + 1
    if COUNT_FILE:
        counts = {}
        try:
            with open(COUNT_FILE, encoding="utf-8") as handle:
                counts = json.load(handle)
        except (OSError, ValueError):
            pass
        counts["tanh"] = counts.get("tanh", 0) + 1
        with open(COUNT_FILE, "w", encoding="utf-8") as handle:
            json.dump(counts, handle)


class _TanhFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        output = _load_forward(_ACTIVE_IMPL)(x)
        ctx.save_for_backward(output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (output,) = ctx.saved_tensors
        grad = _load_backward()(grad_output.contiguous(), output.contiguous())
        return grad


def tanh_aten(self: torch.Tensor) -> torch.Tensor:
    _bump()
    if torch.is_grad_enabled() and self.requires_grad:
        return _TanhFn.apply(self)
    return _load_forward(_ACTIVE_IMPL)(self)


def register_a1(
    dispatch_key: str = "AutogradCUDA", counter: dict | None = None,
    impl: str = "native", platform: str | None = None,
) -> list[torch.library.Library]:
    """以 canonical/compatibility 双键注册，并保持 Library 生命周期。"""
    global _ACTIVE_IMPL, _REGISTERED_KEYS
    pairs = {
        "AutogradCUDA": ("AutogradCUDA", "CUDA"),
        "CUDA": ("AutogradCUDA", "CUDA"),
    }
    if dispatch_key not in pairs:
        raise RuntimeError(
            "tanh P800 supports AutogradCUDA or CUDA, got "
            f"{dispatch_key!r}")
    if platform is not None and platform not in _SUPPORTED_PLATFORMS:
        raise RuntimeError(
            f"unknown platform={platform!r}; supported: "
            f"{sorted(_SUPPORTED_PLATFORMS)}")
    _load_forward(impl)
    keys = pairs[dispatch_key]
    if _LIBS:
        if keys != _REGISTERED_KEYS or impl != _ACTIVE_IMPL:
            raise RuntimeError(
                f"tanh already registered for {_REGISTERED_KEYS} with "
                f"impl={_ACTIVE_IMPL!r}; cannot switch to {keys}/{impl!r}")
        if counter is not None and all(c is not counter for c in _COUNTERS):
            _COUNTERS.append(counter)
        return [_LIBS[key] for key in _REGISTERED_KEYS]

    new_libs: dict[str, torch.library.Library] = {}
    for key in keys:
        lib = torch.library.Library("aten", "IMPL")
        lib.impl("tanh", tanh_aten, key)
        new_libs[key] = lib
    _LIBS.update(new_libs)
    _ACTIVE_IMPL = impl
    _REGISTERED_KEYS = keys
    if counter is not None and all(c is not counter for c in _COUNTERS):
        _COUNTERS.append(counter)
    return [_LIBS[key] for key in _REGISTERED_KEYS]


register = register_a1
