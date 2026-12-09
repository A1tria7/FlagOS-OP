"""Compatibility imports for the original PPU matmul module."""
from .backends.thead_ppu import (
    PLATFORM, SUPPORTED_DEVICE_TYPES, SUPPORTED_DTYPES, _device_is_ppu,
    _has_ppu_stack, _matmul_route, _should_fold, _validate, matmul_ppu,
    matmul_ppu_direct,
)

__all__ = ["PLATFORM", "SUPPORTED_DEVICE_TYPES", "SUPPORTED_DTYPES",
           "matmul_ppu", "matmul_ppu_direct"]
