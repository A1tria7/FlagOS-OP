"""Compatibility imports for the original P800 Triton module."""
from .backends.p800_kunlunxin import (
    _matmul_kernel, matmul_p800 as matmul_triton,
    matmul_backward_p800 as matmul_backward_triton,
)

__all__ = ["matmul_triton", "matmul_backward_triton"]
