"""Native (no FlagGems, no wheel) copy probes for issue #88. Each case runs in its own
process because a CUDA 'invalid device function' error poisons the context.

Usage: native_copy_probe.py <case> [device]
"""
import sys

import torch
import torch_xmlir  # noqa: F401  vendor extension first

case = sys.argv[1]
device = sys.argv[2] if len(sys.argv) > 2 else "cuda:0"
torch.cuda.set_device(0)


def report(label, fn):
    try:
        out = fn()
        torch.cuda.synchronize()
        ok = bool(torch.isfinite(out).all()) if out.is_floating_point() else True
        print(f"{label:60s} -> OK shape={tuple(out.shape)} contiguous={out.is_contiguous()} finite={ok}")
    except BaseException as exc:  # noqa: BLE001
        first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        print(f"{label:60s} -> {type(exc).__name__}: {first[:150]}")


x = torch.randn(32, 16, device=device)
if case == "transpose2d":
    report("x[32,16].t().contiguous()", lambda: x.t().contiguous())
elif case == "copy_into_transposed_view":
    report("y.copy_(x.t())  (dst non-contiguous view)", lambda: torch.empty(16, 32, device=device).copy_(x.t()))
elif case == "permute3d":
    x3 = torch.randn(2, 3, 4, device=device)
    report("x[2,3,4].permute(1,0,2).contiguous()", lambda: x3.permute(1, 0, 2).contiguous())
elif case == "contiguous_copy":
    report("y.copy_(x)  (both contiguous)", lambda: torch.empty_like(x).copy_(x))
elif case == "index_select":
    idx = torch.tensor([1, 1, 3, 2, 0, 4], device=device)
    report("aten::index_select(x[32,16], 0, idx[6])", lambda: torch.ops.aten.index_select(x, 0, idx))
elif case == "index_add_small":
    # spmm consumer backward shape: 4 rows
    rows = torch.tensor([0, 0, 1, 2], device=device)
    src = torch.randn(4, 4, device=device)
    out = torch.zeros(3, 4, device=device)
    report("out[3,4].index_add_(0, rows[4], src[4,4])", lambda: out.index_add_(0, rows, src))
elif case == "index_add_small_alpha":
    rows = torch.tensor([0, 0, 1, 2], device=device)
    src = torch.randn(4, 4, device=device)
    out = torch.zeros(3, 4, device=device)
    report("out[3,4].index_add_(0, rows, src, alpha=1.0)", lambda: out.index_add_(0, rows, src, alpha=1.0))
elif case == "index_add_func":
    rows = torch.tensor([0, 0, 1, 2], device=device)
    src = torch.randn(4, 4, device=device)
    out = torch.zeros(3, 4, device=device)
    report("out.index_add(0, rows, src) (functional)", lambda: out.index_add(0, rows, src))
elif case == "index_add_large":
    rows = torch.randint(0, 4096, (5330,), device=device)
    src = torch.randn(5330, 32, device=device)
    out = torch.zeros(4096, 32, device=device)
    report("out[4096,32].index_add_(0, rows[5330], src[5330,32])", lambda: out.index_add_(0, rows, src))
elif case == "index_add_col":
    rows = torch.tensor([0, 2, 1, 2], device=device)
    src = torch.randn(4, 3, device=device)
    out = torch.zeros(4, 3, device=device)
    report("out[4,3].index_add_(1, idx[4], src[4,3])", lambda: out.index_add_(1, rows, src))
else:
    raise SystemExit("unknown case")
