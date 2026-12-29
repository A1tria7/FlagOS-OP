# op 层验证: A1 aten::to 四重载双键注册 → 单次精确计数 → 零拷贝别名 / D2H / autograd 零告警 / inference_mode 命中。
#
# Daizijian258 2026-12-25-fix 新增 Ascend 910C aten::to op 层验证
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
    from reference import to_reference

    dev = profile.torch_device
    if str(dev).startswith("npu"):
        import torch_npu  # noqa: F401

    # 注册前取原生参考
    x = torch.randn(256, 128, dtype=torch.float16, device=dev)
    ref_fp32 = to_reference(x, dtype=torch.float32)
    xt = torch.randn(256, 128, dtype=torch.bfloat16, device=dev).t()
    ref_xt_pres = to_reference(xt, dtype=torch.float32)
    ref_xt_contig = to_reference(xt, dtype=torch.float32, memory_format=torch.contiguous_format)
    other_t = torch.empty(4, dtype=torch.float32, device=dev)

    reg.CALL_COUNT["to"] = 0
    _CALLS = {"n": 0}
    lib = reg.register_a1(profile.dispatch_key, counter=_CALLS)
    assert lib is not None

    # 1) 重载 1: to.dtype（含 .float() / .half() 简写 API）且验证单次精确计数（无双键重复计数）
    c0 = _CALLS["n"]
    out_dt = x.to(torch.float32)
    assert _CALLS["n"] == c0 + 1, f"to.dtype 命中计数异常: {c0} -> {_CALLS['n']}"
    assert torch.equal(out_dt, ref_fp32)
    out_f = x.float()
    assert _CALLS["n"] == c0 + 2 and torch.equal(out_f, ref_fp32)

    # 2) 重载 2: to.device（NPU 同设备转换与 NPU->CPU D2H）
    c1 = _CALLS["n"]
    out_d2h = x.to("cpu", torch.float32)
    assert _CALLS["n"] == c1 + 1 and out_d2h.device.type == "cpu"
    assert torch.equal(out_d2h, ref_fp32.cpu())

    # 3) 重载 3: to.other
    c2 = _CALLS["n"]
    out_oth = xt.to(other_t)
    assert _CALLS["n"] == c2 + 1 and out_oth.stride() == ref_xt_pres.stride()
    assert torch.equal(out_oth, ref_xt_pres)

    # 4) 重载 4: to.dtype_layout（关键字调用 + copy=False 别名 vs copy=True 新存储 + memory_format）
    c3 = _CALLS["n"]
    out_alias = x.to(dtype=torch.float16, copy=False)
    assert _CALLS["n"] == c3 + 1 and (out_alias is x), "copy=False 未返回 self 别名"
    out_copy = x.to(dtype=torch.float16, copy=True)
    assert _CALLS["n"] == c3 + 2 and (out_copy is not x) and torch.equal(out_copy, x)
    out_contig = xt.to(dtype=torch.float32, memory_format=torch.contiguous_format)
    assert _CALLS["n"] == c3 + 3 and out_contig.is_contiguous() and torch.equal(out_contig, ref_xt_contig)

    # 5) Autograd: 零 VariableFallbackKernel 告警 + 精确反向梯度 + 别名保留 grad_fn + 整型转换剥离 grad
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gx = torch.randn(32, 64, dtype=torch.float16, device=dev, requires_grad=True)
        # 别名路径保留 requires_grad 且 gx_alias is gx
        gx_alias = gx.to(torch.float16)
        assert gx_alias is gx and gx_alias.requires_grad
        # 浮点转换建立 _ToAutogradFn
        gy = gx.to(torch.float32)
        assert gy.requires_grad
        (gy * 3.0).sum().backward()
        # 整型转换自动剥离 requires_grad
        gi = gx.to(torch.int32)
        assert not gi.requires_grad
    fallback_warns = [w for w in caught if "not registered to the Autograd key" in str(w.message)]
    assert not fallback_warns, f"触发了 VariableFallbackKernel 告警: {fallback_warns}"
    assert gx.grad is not None and gx.grad.dtype == torch.float16
    assert float(gx.grad.float().sum().cpu().item()) == float(32 * 64 * 3.0)

    # 6) inference_mode 下经 PrivateUse1 基键精确命中
    with torch.inference_mode():
        im_before = _CALLS["n"]
        im_x = torch.ones(16, 16, dtype=torch.bfloat16, device=dev)
        im_y = im_x.to(torch.float32)
        assert _CALLS["n"] == im_before + 1, f"inference_mode 下 aten::to 未命中: {im_before} -> {_CALLS['n']}"
        assert float(im_y.sum().cpu().item()) == 256.0

    if hasattr(lib, "_destroy"):
        lib._destroy()
    del lib

    return {
        "ok": True,
        "registered": "aten::to.{dtype,device,other,dtype_layout}@(AutogradPrivateUse1+PrivateUse1)",
        "intercepted_calls": reg.CALL_COUNT["to"],
    }


if __name__ == "__main__":
    from common.device import load_profile

    print(run(load_profile(sys.argv[1] if len(sys.argv) > 1 else "ascend910")))
