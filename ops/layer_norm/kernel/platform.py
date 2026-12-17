"""layer_norm 多平台 facade（thead-ppu 首平台 + ascend910, issue #72）。"""
from __future__ import annotations

import importlib

_OP = "layer_norm"
PLATFORM_MODULES = {"thead-ppu": "thead_ppu", "ascend910": "ascend910"}
DISPATCH_KEYS = {"thead-ppu": "AutogradCUDA",
                 "ascend910": "AutogradPrivateUse1"}
ASCEND_BASE_KEY = "PrivateUse1"


def get_backend(profile_name: str):
    try:
        mod_name = PLATFORM_MODULES[profile_name]
    except KeyError:
        raise RuntimeError(
            f"{_OP} 不支持 profile={profile_name!r}, 已交付: "
            f"{sorted(PLATFORM_MODULES)}") from None
    return importlib.import_module(f".{mod_name}", __package__)


def backend_fn(backend, name: str):
    candidates = (name, f"{name}_ppu")
    for candidate in candidates:
        fn = getattr(backend, candidate, None)
        if fn is not None:
            return fn
    raise AttributeError(f"{backend.__name__} 未提供 {candidates}")