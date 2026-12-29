"""昆仑芯 P800：FlagGems pointwise_dynamic 稳定 tanh 实现。"""
from __future__ import annotations

import flag_gems
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._kunlunxin.utils.codegen_config_utils import (
    CodeGenConfig,
)
from flag_gems.runtime.backend._kunlunxin.utils.pointwise_dynamic import (
    pointwise_dynamic,
)

# wt-2026-12-13-fix
# wt <liyanze1560495@hotmail.com>

PLATFORM = "p800-kunlunxin"

_CONFIG = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=True,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=_CONFIG)
@triton.jit
def _tanh_stable_pointwise(x):
    x_fp32 = x.to(tl.float32)
    magnitude = 1.0 - 2.0 / (tl.exp(2.0 * tl.abs(x_fp32)) + 1.0)
    result = tl.where(x_fp32 < 0.0, -magnitude, magnitude)
    return tl.where(x_fp32 == 0.0, x_fp32, result)


def tanh_kunlunxin(x):
    with torch_device_fn.device(x.device):
        return _tanh_stable_pointwise(x)


def tanh_backward_kunlunxin(grad_output, output):
    with torch_device_fn.device(output.device):
        return flag_gems.tanh_backward(grad_output, output)
