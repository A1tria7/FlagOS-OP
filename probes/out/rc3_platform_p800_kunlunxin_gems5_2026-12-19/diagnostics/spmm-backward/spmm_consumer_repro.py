"""Diagnostic for issue #88: spmm light-consumer backward failure on p800-kunlunxin-gems5.

The installed-check consumer (scripts/verify_installed.py::_consumer, op == "spmm") builds
a 3x3 CSR with 4 nnz and a 3x4 rhs, calls torch.sparse.mm and takes grads w.r.t. values and
rhs. This script reproduces it with the candidate code taken from the fixed RC3 source
(the same kernel/autograd files the wheel packages), then isolates the failing statement.
No wheel is installed; nothing is patched.

Usage: spmm_consumer_repro.py <candidate source root> [device]
"""
import math
import sys
import traceback
from pathlib import Path

import torch
import torch_xmlir  # noqa: F401  vendor extension first

root = Path(sys.argv[1]).resolve()
device = sys.argv[2] if len(sys.argv) > 2 else "cuda:0"
sys.path.insert(0, str(root))
torch.cuda.set_device(0)


def tensor(*shape, grad=False):
    values = [math.sin(i * .37 + .19) * .1 for i in range(math.prod(shape))]
    return torch.tensor(values, dtype=torch.float32).reshape(shape).to(device).requires_grad_(grad)


def inputs():
    crow = torch.tensor([0, 2, 3, 4], dtype=torch.int64, device=device)
    col = torch.tensor([0, 2, 1, 2], dtype=torch.int64, device=device)
    values = torch.tensor([.2, -.3, .4, .5], device=device, requires_grad=True)
    rhs = tensor(3, 4, grad=True)
    sparse = torch.sparse_csr_tensor(crow, col, values, size=(3, 3), device=device)
    return sparse, values, rhs


def attempt(label, fn):
    try:
        out = fn()
        torch.cuda.synchronize()
        print(f"[OK   ] {label}")
        return out
    except BaseException as exc:  # noqa: BLE001
        print(f"[FAIL ] {label}: {type(exc).__name__}: {str(exc).strip().splitlines()[0][:200]}")
        tb = traceback.format_exc().splitlines()
        frames = [l.strip() for l in tb if l.strip().startswith("File") and ("spmm" in l or "torch/" in l)]
        for f in frames[-4:]:
            print("          ", f[:200])
        return None


print("torch", torch.__version__, "| device", device, "| source", root)
from ops.spmm.kernel import p800_kunlunxin as backend  # noqa: E402
from ops.spmm.kernel import autograd as cand_autograd  # noqa: E402

print("\n[1] exact consumer path through the candidate autograd wrapper (what the wheel registers)")
sparse, values, rhs = inputs()
out = attempt("candidate apply(csr, dense, backend) forward",
              lambda: cand_autograd.apply(sparse, rhs, backend))
if out is not None:
    loss = out.square().mean()
    attempt("torch.autograd.grad(loss, (values, rhs))",
            lambda: torch.autograd.grad(loss, (values, rhs)))

print("\n[2] direct backend calls, same inputs (no autograd wrapper)")
sparse, values, rhs = inputs()
out = backend.spmm(sparse, rhs)
torch.cuda.synchronize()
print("[OK   ] backend.spmm(csr, rhs) forward, finite:", bool(torch.isfinite(out).all()))
g = torch.ones_like(out)
attempt("backend.spmm_backward(csr, rhs, g)", lambda: backend.spmm_backward(sparse, rhs, g))

print("\n[3] isolate the statements of spmm_backward with the same tensors")
rows, col, val = backend._coo(sparse)
dense = rhs.detach()
gn = g.contiguous().float()
d_vals = torch.zeros(4, dtype=torch.float32, device=device)
dB = torch.zeros(dense.shape, dtype=torch.float32, device=device)
a = attempt("d_vals[0:4] = (g[rows] * dense[col]).sum(-1)",
            lambda: d_vals.__setitem__(slice(0, 4), (gn.index_select(0, rows) * dense.float().index_select(0, col)).sum(-1)))
src = val.detach().float().unsqueeze(1) * gn.index_select(0, rows)
print("        index:", col.dtype, tuple(col.shape), "| source:", src.dtype, tuple(src.shape),
      "contiguous", src.is_contiguous(), "| self:", dB.dtype, tuple(dB.shape), "requires_grad", dB.requires_grad)
attempt("dB.index_add_(0, col, src)", lambda: dB.index_add_(0, col, src))
attempt("dB.index_add_(0, col, src.detach().contiguous().clone())",
        lambda: dB.index_add_(0, col, src.detach().contiguous().clone()))
val_grad = val.detach().clone().requires_grad_(True)
src2 = val_grad.float().unsqueeze(1) * gn.index_select(0, rows)
print("        (source built from a leaf that requires grad; grad mode enabled:",
      torch.is_grad_enabled(), ")")
attempt("dB.index_add_(0, col, src2)  [source produced under grad mode]", lambda: dB.index_add_(0, col, src2))
with torch.no_grad():
    val_grad2 = val.detach().clone().requires_grad_(True)
    src3 = val_grad2.float().unsqueeze(1) * gn.index_select(0, rows)
    attempt("no_grad: dB.index_add_(0, col, src3)", lambda: dB.index_add_(0, col, src3))
