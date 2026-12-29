# op 层验证: A1 aten::_to_copy 注册 → 拦截命中 → 新分配/步长/H2D/D2H/autograd/inference_mode 验证。
#
# Daizijian258 2026-12-25-fix 新增 Ascend 910C aten::_to_copy op 层验证
# # Daizijian258 <Fighter141@users.noreply.github.com>
from __future__ import annotations

import sys
import warnings
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OP_DIR))
sys.path.insert(0, str(OP_DIR.parent.parent))


def run(profile):
    import torch

    import register as reg
    from reference import _to_copy_reference

    dev = profile.torch_device
    if str(dev).startswith("npu"):
        import torch_npu  # noqa: F401

    # 注册前先取原生参考
    x = torch.randn(512, 512, dtype=torch.bfloat16, device=dev)
    ref_fp32 = _to_copy_reference(x, dtype=torch.float32)
    xt = torch.randn(256, 128, dtype=torch.float16, device=dev).t()
    ref_xt_pres = _to_copy_reference(xt, dtype=torch.float32)
    ref_xt_contig = _to_copy_reference(xt, dtype=torch.float32, memory_format=torch.contiguous_format)

    reg.CALL_COUNT["_to_copy"] = 0
    _CALLS = {"n": 0}
    lib = reg.register_a1(profile.dispatch_key, counter=_CALLS)
    assert lib is not None

    # 1) 直调 aten::_to_copy.default 拦截验证
    before = reg.CALL_COUNT["_to_copy"]
    out = torch.ops.aten._to_copy.default(x, dtype=torch.float32)
    assert reg.CALL_COUNT["_to_copy"] > before, "aten::_to_copy 未被拦截"
    assert _CALLS["n"] > 0, "counter 未记入"
    assert out is not x and torch.equal(out, ref_fp32)

    # 2) 公开 Tensor.to 经默认 CompositeImplicitAutograd 落入 aten::_to_copy
    c_before = _CALLS["n"]
    out_pres = xt.to(dtype=torch.float32)
    out_contig = xt.to(dtype=torch.float32, memory_format=torch.contiguous_format)
    assert _CALLS["n"] >= c_before + 2, "Tensor.to 未经 _to_copy 命中"
    assert out_pres.stride() == ref_xt_pres.stride() and torch.equal(out_pres, ref_xt_pres)
    assert out_contig.is_contiguous() and torch.equal(out_contig, ref_xt_contig)

    # 3) BackendSelect CPU->NPU (H2D) 与 NPU->CPU (D2H + pin_memory=True) 零递归验证
    h_in = torch.randint(0, 256, (33, 129), dtype=torch.int64).to(torch.uint8)
    h2d_before = _CALLS["n"]
    d_mid = h_in.to(device=dev, dtype=torch.float32)
    h_out_plain = d_mid.to(device="cpu", dtype=torch.uint8)
    h_out = torch.ops.aten._to_copy.default(d_mid, device="cpu", dtype=torch.uint8, pin_memory=True)
    assert _CALLS["n"] >= h2d_before + 3, "跨设备 H2D/D2H 未命中 _to_copy"
    assert torch.equal(h_in, h_out_plain) and h_out.is_pinned() and torch.equal(h_in, h_out)

    # 4) _to_copy.out 重载拦截
    out_t = torch.empty(512, 512, dtype=torch.float32, device=dev)
    o_before = _CALLS["n"]
    ret_t = torch.ops.aten._to_copy.out(x, out=out_t)
    assert _CALLS["n"] == o_before + 1 and ret_t is out_t and torch.equal(out_t, ref_fp32)

    # 5) Autograd ToCopyBackward0 零告警 + inference_mode 命中 + channels_last 错误契约
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gx = torch.randn(32, 64, dtype=torch.float16, device=dev, requires_grad=True)
        gy = torch.ops.aten._to_copy.default(gx, dtype=torch.float32)
        (gy * 2.0).sum().backward()
    fallback_warns = [w for w in caught if "not registered to the Autograd key" in str(w.message)]
    assert not fallback_warns, f"不应触发 VariableFallback 告警: {fallback_warns}"
    assert gx.grad is not None and gx.grad.dtype == torch.float16
    assert float(gx.grad.float().sum().cpu().item()) == float(32 * 64 * 2.0)

    with torch.inference_mode():
        im_before = _CALLS["n"]
        im_x = torch.ones(16, 16, dtype=torch.float16, device=dev)
        im_y = torch.ops.aten._to_copy.default(im_x, dtype=torch.float32)
        assert _CALLS["n"] == im_before + 1, "inference_mode 未命中 _to_copy"
        assert float(im_y.sum().cpu().item()) == 256.0

    try:
        torch.ops.aten._to_copy.default(
            torch.randn(2, 4, 8, 8, device=dev), memory_format=torch.channels_last
        )
        raise AssertionError("Ascend NPU channels_last _to_copy 应抛出 RuntimeError")
    except RuntimeError:
        pass

    if hasattr(lib, "_destroy"):
        lib._destroy()
    del lib

    return {
        "ok": True,
        "registered": f"aten::_to_copy@{profile.dispatch_key}",
        "intercepted_calls": reg.CALL_COUNT["_to_copy"],
    }


if __name__ == "__main__":
    from common.device import load_profile

    print(run(load_profile(sys.argv[1] if len(sys.argv) > 1 else "ascend910")))
