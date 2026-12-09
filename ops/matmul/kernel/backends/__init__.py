"""Matmul backend selection by platform and accelerator stack."""
from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec

_BACKENDS = {
    "thead-ppu": "thead_ppu",
    "p800-kunlunxin": "p800_kunlunxin",
}
_ALIASES = {
    "thead-ppu-c2": "thead-ppu",
    "p800-kunlunxin-gems5": "p800-kunlunxin",
}


def backend_name(platform: str) -> str:
    try:
        return _BACKENDS[_ALIASES.get(platform, platform)]
    except KeyError:
        raise RuntimeError(
            f"unknown matmul platform {platform!r}, expected {', '.join(_BACKENDS)}"
        ) from None


def load_backend(name: str):
    return import_module(f".{name}", __package__)


def probe_ok(name: str) -> bool:
    if name == "p800_kunlunxin":
        return find_spec("torch_xmlir") is not None and load_backend(name).has_p800_stack()
    if name == "thead_ppu":
        return load_backend(name)._has_ppu_stack()
    return False


def detect_platform() -> str | None:
    for platform in ("p800-kunlunxin", "thead-ppu"):
        if probe_ok(_BACKENDS[platform]):
            return platform
    return None
