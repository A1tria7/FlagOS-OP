"""Pure-stack probes (no FlagOS-OP code) for the two issue #88 failures that are not caused by
candidate statements. Each case runs in its own process. Set CUDA_LAUNCH_BLOCKING=1 to
localize asynchronous launch errors.

Usage: pure_stack_probe.py <case> [device]
  sparse_mask          stock autograd formula of torch.sparse_csr_tensor(values) on the device
  index_select_gems    flag_gems.enable() + aten::index_select (what the candidate embedding calls)
  permute_contiguous   flag_gems.enable() + x.t().contiguous()
  copy_t_gems          flag_gems.enable() + empty.copy_(x.t())
  index_select_plain   aten::index_select without flag_gems
"""
import sys

import torch
import torch_xmlir  # noqa: F401  vendor extension first

case = sys.argv[1]
device = sys.argv[2] if len(sys.argv) > 2 else "cuda:0"
torch.cuda.set_device(0)
crow = torch.tensor([0, 2, 3, 4], dtype=torch.int64, device=device)
col = torch.tensor([0, 2, 1, 2], dtype=torch.int64, device=device)


def report(label, fn):
    try:
        out = fn()
        torch.cuda.synchronize()
        print(f"[OK   ] {label}")
        return out
    except BaseException as exc:  # noqa: BLE001
        print(f"[FAIL ] {label}: {type(exc).__name__}: {str(exc).strip().splitlines()[0][:230]}")
        return None


print(f"case={case} device={device} CUDA_LAUNCH_BLOCKING={__import__('os').environ.get('CUDA_LAUNCH_BLOCKING')}")

if case == "sparse_mask":
    values = torch.tensor([.2, -.3, .4, .5], device=device, requires_grad=True)
    sparse = torch.sparse_csr_tensor(crow, col, values, size=(3, 3), device=device)
    print("grad_fn:", type(sparse.grad_fn).__name__)
    grad_csr = torch.sparse_csr_tensor(crow, col, torch.randn(4, device=device), size=(3, 3))
    report("grad_csr.to_dense()", lambda: grad_csr.to_dense())
    report("dense.sparse_mask(sparse)  [the op the stock formula calls]",
           lambda: torch.randn(3, 3, device=device).sparse_mask(sparse.detach()))
    # The stock formula itself, driven by autograd on a dense consumer of sparse.values().
    loss = sparse.values().square().sum()
    report("autograd.grad(sum(sparse.values()**2), values)  [SparseCompressedTensorBackward0]",
           lambda: torch.autograd.grad(loss, (values,)))
elif case == "index_select_gems":
    import flag_gems
    flag_gems.enable()
    w = torch.randn(32, 16, device=device)
    idx = torch.tensor([1, 1, 3, 2, 0, 4], device=device)
    report("flag_gems.enable(); aten::index_select(w[32,16], 0, idx[6])",
           lambda: torch.ops.aten.index_select(w, 0, idx))
elif case == "permute_contiguous":
    import flag_gems
    flag_gems.enable()
    w = torch.randn(32, 16, device=device)
    report("flag_gems.enable(); w.t().contiguous()", lambda: w.t().contiguous())
elif case == "copy_t_gems":
    import flag_gems
    flag_gems.enable()
    w = torch.randn(32, 16, device=device)
    report("flag_gems.enable(); empty(16,32).copy_(w.t())", lambda: torch.empty(16, 32, device=device).copy_(w.t()))
elif case == "index_select_plain":
    w = torch.randn(32, 16, device=device)
    idx = torch.tensor([1, 1, 3, 2, 0, 4], device=device)
    report("aten::index_select(w[32,16], 0, idx[6])  (no flag_gems)", lambda: torch.ops.aten.index_select(w, 0, idx))
else:
    raise SystemExit("unknown case")
