"""``aten::tanh`` 的 FlagGems/Triton 实现与安全回退。"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

# wt-2026-12-13-fix
# wt <liyanze1560495@hotmail.com>

PLATFORM = "flaggems-triton"
_SUPPORTED = (torch.float16, torch.bfloat16, torch.float32)
_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)


@triton.jit
def _tanh_small_no_mask_kernel(
    x_ptr, y_ptr, N_ELEMENTS: tl.constexpr,
):
    """P800/XMLIR 的 1～256 元素无 mask 边界路径。"""
    offsets = tl.arange(0, 256)
    safe_offsets = tl.minimum(offsets, N_ELEMENTS - 1)
    x = tl.load(x_ptr + safe_offsets).to(tl.float32)
    # 不调用当前 XPU tanh shim：FlagGems 5.0/P800 实测会在小张量停住。
    # 绝对值形式避免负大值先下溢；零值直接回传输入以保留 -0.0 符号。
    magnitude = 1.0 - 2.0 / (tl.exp(2.0 * tl.abs(x)) + 1.0)
    result = tl.where(x < 0.0, -magnitude, magnitude)
    result = tl.where(x == 0.0, x, result)
    tl.store(y_ptr + offsets, result)


def tanh_native(x: torch.Tensor) -> torch.Tensor:
    """绕过当前 CUDA 注册，避免 A1 native 路径递归。"""
    return torch.ops.aten.tanh.default.redispatch(_FALLBACK_KEYSET, x)


def _eligible(x: torch.Tensor) -> bool:
    return x.layout == torch.strided and x.dtype in _SUPPORTED


def _restore(result: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    return result.reshape(shape)


def _backend_for(device_type: str):
    try:
        from .backends import get_backend
    except ImportError:
        from kernel.backends import get_backend
    return get_backend(device_type)


def tanh_flaggems(x: torch.Tensor) -> torch.Tensor:
    """复用 FlagGems tanh；空张量和 P800 小张量边界显式收口。"""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"tanh expects a Tensor, got {type(x)!r}")
    if not _eligible(x):
        return tanh_native(x)
    if x.numel() == 0:
        return torch.empty_like(x)
    backend = _backend_for(x.device.type)
    if backend is None:
        return tanh_native(x)

    shape = x.shape
    source = x.reshape(1) if x.ndim == 0 else x
    source = source if source.is_contiguous() else source.contiguous()

    # 当前 P800/XMLIR 的 FlagGems pointwise_dynamic tanh 在小张量会阻塞。
    # 对 1～256 元素统一扩展到 256 lane，越界 lane 重读最后一个合法元素，
    # 全程无 mask，最后裁剪回原 shape。
    if source.numel() <= 256:
        # P800 直接从 fp32 表达式写 bf16 小缓冲会停在设备同步；先写 fp32
        # 临时缓冲，再由 ATen 完成 dtype 转换。
        storage = torch.empty(256, dtype=torch.float32,
                              device=source.device)
        with torch_device_fn.device(source.device):
            _tanh_small_no_mask_kernel[(1,)](
                source, storage, N_ELEMENTS=source.numel())
        result = storage[:source.numel()].to(source.dtype)
        return _restore(result, shape)

    return _restore(backend.tanh_kunlunxin(source), shape)


def tanh_backward_flaggems(
    grad_output: torch.Tensor, output: torch.Tensor,
) -> torch.Tensor:
    """计算 ``grad_output * (1 - output**2)``，优先 FlagGems 后端。"""
    if not isinstance(grad_output, torch.Tensor) \
            or not isinstance(output, torch.Tensor):
        raise TypeError("tanh backward expects Tensor grad_output/output")
    if grad_output.shape != output.shape:
        raise ValueError("grad_output and output must have identical shapes")
    if grad_output.dtype != output.dtype:
        raise ValueError("grad_output and output must have identical dtypes")
    if not (_eligible(grad_output) and _eligible(output)):
        return grad_output * (1.0 - output * output)
    if output.numel() == 0:
        return torch.empty_like(output)
    backend = _backend_for(output.device.type)
    if backend is None:
        return grad_output * (1.0 - output * output)

    shape = output.shape
    y = output.reshape(1) if output.ndim == 0 else output
    dy = grad_output.reshape(1) if grad_output.ndim == 0 else grad_output
    y = y if y.is_contiguous() else y.contiguous()
    dy = dy if dy.is_contiguous() else dy.contiguous()
    if y.numel() <= 256:
        # bf16 的双输入专用 kernel 在当前 XMLIR 栈会停在设备同步；小张量
        # 直接采用 fp32 ATen 组合，避免调用 tanh 且不会重入本算子注册。
        result = (dy.float() * (1.0 - y.float() * y.float())).to(y.dtype)
        return _restore(result, shape)

    return _restore(backend.tanh_backward_kunlunxin(dy, y), shape)


tanh_triton = tanh_flaggems
