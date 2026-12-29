"""Diagnostic for issue #88: which operator makes the spmm light-consumer backward fail
inside the autograd engine on p800-kunlunxin-gems5.

The candidate's own backward statements all run when called directly (see
spmm_consumer_repro.py); the failure only appears when the engine routes a CSR gradient to
the leaf ``values`` created by torch.sparse_csr_tensor (grad_fn =
SparseCompressedTensorBackward0, i.e. PyTorch's stock autograd formula). This script logs
every ATen op the engine runs below autograd with a TorchDispatchMode, on CPU (stock
semantics) and on the accelerator, with a fresh graph for each request.

Usage: spmm_autograd_engine_trace.py <candidate source root> [device]
"""
import sys
from collections import Counter
from pathlib import Path

import torch
import torch_xmlir  # noqa: F401  vendor extension first

root = Path(sys.argv[1]).resolve()
device = sys.argv[2] if len(sys.argv) > 2 else "cuda:0"
sys.path.insert(0, str(root))
from ops.spmm.kernel import p800_kunlunxin as backend  # noqa: E402
from ops.spmm.kernel import autograd as cand_autograd  # noqa: E402


class Log(torch.utils._python_dispatch.TorchDispatchMode):
    def __init__(self):
        self.calls = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls.append((str(func), tuple(a.dtype for a in args if isinstance(a, torch.Tensor))))
        return func(*args, **(kwargs or {}))


def build(dev):
    crow = torch.tensor([0, 2, 3, 4], dtype=torch.int64, device=dev)
    col = torch.tensor([0, 2, 1, 2], dtype=torch.int64, device=dev)
    values = torch.tensor([.2, -.3, .4, .5], device=dev, requires_grad=True)
    rhs = torch.randn(3, 4, device=dev, requires_grad=True)
    sparse = torch.sparse_csr_tensor(crow, col, values, size=(3, 3), device=dev)
    return sparse, values, rhs


def cpu_forward(sparse, rhs):
    """Stock stand-in with the same contract as the candidate: CSR grad + dense grad."""

    class F(torch.autograd.Function):
        @staticmethod
        def forward(ctx, csr, dense):
            ctx.save_for_backward(csr, dense)
            return csr.to_dense() @ dense

        @staticmethod
        def backward(ctx, g):
            csr, dense = ctx.saved_tensors
            rows, col, _val = backend._coo(csr)
            d_vals = (g @ dense.t())[rows, col]
            grad_csr = torch.sparse_csr_tensor(csr.crow_indices(), csr.col_indices(), d_vals, csr.shape)
            return grad_csr, csr.to_dense().t() @ g
    return F.apply(sparse, rhs)


def scenario(label, dev, forward_fn):
    print(f"\n=== {label} (device {dev}) ===")
    sparse, values, rhs = build(dev)
    print("sparse.requires_grad =", sparse.requires_grad, "| grad_fn =", type(sparse.grad_fn).__name__)
    for name in ("values, rhs", "rhs only", "values only"):
        sparse, values, rhs = build(dev)  # fresh graph each time
        leaves = {"values, rhs": (values, rhs), "rhs only": (rhs,), "values only": (values,)}[name]
        loss = forward_fn(sparse, rhs).square().mean()
        log = Log()
        try:
            with log:
                grads = torch.autograd.grad(loss, leaves)
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            print(f"[OK   ] grad wrt {name}: shapes " + ", ".join(str(tuple(g.shape)) for g in grads))
        except BaseException as exc:  # noqa: BLE001
            print(f"[FAIL ] grad wrt {name}: {type(exc).__name__}: {str(exc).strip().splitlines()[0][:170]}")
        print(f"        {len(log.calls)} ops below autograd:")
        for op, dtypes in log.calls:
            print(f"          {op}  {list(map(str, dtypes))}")


scenario("CPU stock stand-in (no candidate code)", "cpu", cpu_forward)
torch.cuda.set_device(0)
scenario("XPU candidate SparseMm (what the wheel registers)", device, lambda s, d: cand_autograd.apply(s, d, backend))
