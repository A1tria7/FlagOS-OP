"""Diagnostic only: isolate the FlagGems 5.3.5 Ascend efficient-attention
head-dim limit, mirroring the wheel's internal call (no wheel involved)."""
import sys

import torch
import torch_npu  # noqa: F401
from flag_gems.ops._scaled_dot_product_efficient_attention import (
    _scaled_dot_product_efficient_attention as fg,
)

dev = "npu:0"
B, H, S = 1, 2, 4
for dtype in (torch.float16, torch.float32):
    for d in (8, 16, 32, 64):
        q, k, v = [torch.randn(B, H, S, d, device=dev, dtype=dtype) for _ in range(3)]
        try:
            out = fg(q, k, v, None, True, 0.0, False, scale=None)
            torch.npu.synchronize()
            print(f"{str(dtype):16s} head_dim={d:<3d} OK   out={tuple(out[0].shape)}")
        except Exception as e:  # noqa: BLE001
            torch.npu.synchronize()
            print(f"{str(dtype):16s} head_dim={d:<3d} FAIL {type(e).__name__}: {str(e).splitlines()[0][:90]}")
sys.exit(0)
