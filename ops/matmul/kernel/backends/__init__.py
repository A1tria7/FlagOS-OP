"""Matmul backend selection by platform and accelerator stack."""
from __future__ import annotations

from importlib import import_module
from importlib.util import find_spec

_BACKENDS = {
    "thead-ppu": "thead_ppu",
    "ascend910": "ascend910",
    "p800-kunlunxin": "p800_kunlunxin",
    "mlu590": "mlu590",
    "biren": "biren",
}
_ALIASES = {
    "thead-ppu-c2": "thead-ppu",
    "ascend": "ascend910",
    "ascend910-c2-vllm": "ascend910",
    "p800-kunlunxin-gems5": "p800-kunlunxin",
    "cambricon": "mlu590",
    "mlu-baseline": "mlu590",
    "biren166m": "biren",
    "biren-c2-vllm": "biren",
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
    if name == "ascend910":
        return load_backend(name).has_ascend_stack()
    if name == "p800_kunlunxin":
        return find_spec("torch_xmlir") is not None and load_backend(name).has_p800_stack()
    if name == "mlu590":
        return find_spec("torch_mlu") is not None and load_backend(name).has_mlu_stack()
    if name == "biren":
        return load_backend(name).has_biren_stack()
    if name == "thead_ppu":
        return load_backend(name)._has_ppu_stack()
    return False


def detect_platform() -> str | None:
    for platform in (
        "ascend910", "p800-kunlunxin", "mlu590", "biren", "thead-ppu"
    ):
        if probe_ok(_BACKENDS[platform]):
            return platform
    return None
