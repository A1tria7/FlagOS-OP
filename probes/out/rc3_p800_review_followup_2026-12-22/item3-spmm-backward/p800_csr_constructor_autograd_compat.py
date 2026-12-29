"""P800 / XMLIR 1.0.0.1 compatibility for gradients of CSR ``values``.

On this stack ``torch.sparse_csr_tensor(crow, col, values)`` dispatches
``aten::sparse_compressed_tensor.comp_plain_value_size`` (grad_fn
SparseCompressedTensorBackward0). Its generated backward is
``sparse_mask(grad.to_dense(), self).values()``, and XMLIR's ``sparse_mask`` needs a bool
``index_add_`` that it does not implement::

    [XDNN_UNIMPLEMENTED] scalar type of (ret, index) : (kbool, kint64) combined is unsupported
    RuntimeError: [NOT IMPLEMENTED]: error code= 4(.../aten_capture/eager_customized/index_add.cpp:214)

So any gradient that flows back to the ``values`` leaf of a CSR tensor fails, although the
SpMM implementation's own forward and backward run correctly. This module replaces the
AutogradCUDA kernel of that one op. The mathematical content is "keep the gradient entries
that sit on the tensor's own sparsity pattern":

* the gradient carries the same pattern (every SpMM backward does) -> ``grad.values()``;
* otherwise gather the pattern positions from the dense gradient.

Scope and caveats (to be reviewed before shipping anywhere):

* it is a process-wide override of a stock ATen op's autograd kernel for CUDA(XPU) tensors;
* CSR and CSC layouts only; block-compressed layouts raise ``NotImplementedError``;
* it is a workaround for a vendor gap, not a fix of the vendor gap.

Usage::

    import p800_csr_constructor_autograd_compat
    p800_csr_constructor_autograd_compat.install()
"""
import torch

OP = "sparse_compressed_tensor.comp_plain_value_size"
_KEYSET = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
_LIBRARY = None


class _SparseCompressedTensorCuda(torch.autograd.Function):
    @staticmethod
    def forward(ctx, compressed_indices, plain_indices, values, size, dtype, layout, device, pin_memory):
        ctx.save_for_backward(compressed_indices, plain_indices)
        # the dispatcher hands Layout objects to Python kernels; ints also occur
        ctx.layout = layout if isinstance(layout, torch.layout) else torch.layout(int(layout))
        return torch.ops.aten.sparse_compressed_tensor.comp_plain_value_size.redispatch(
            _KEYSET, compressed_indices, plain_indices, values, size,
            dtype=dtype, layout=layout, device=device, pin_memory=pin_memory)

    @staticmethod
    def backward(ctx, grad):
        compressed, plain = ctx.saved_tensors
        is_csr = ctx.layout == torch.sparse_csr
        if not is_csr and ctx.layout != torch.sparse_csc:
            raise NotImplementedError(
                f"layout {ctx.layout} is not covered by the CSR/CSC autograd compatibility path")
        if grad.layout == ctx.layout and is_csr:
            same = (torch.equal(grad.crow_indices(), compressed)
                    and torch.equal(grad.col_indices(), plain))
            if same:
                return None, None, grad.values(), None, None, None, None, None
        dense = grad if grad.layout == torch.strided else grad.to_dense()
        leading = dense.shape[0] if is_csr else dense.shape[1]
        counts = compressed[1:] - compressed[:-1]
        rows = torch.repeat_interleave(torch.arange(leading, device=dense.device), counts)
        picked = dense[rows, plain] if is_csr else dense[plain, rows]
        return None, None, picked, None, None, None, None, None


def _autograd_cuda(compressed_indices, plain_indices, values, size, *, dtype=None, layout=None,
                   device=None, pin_memory=False):
    return _SparseCompressedTensorCuda.apply(compressed_indices, plain_indices, values, size,
                                             dtype, layout, device, pin_memory)


def install():
    """Install the override once per process. Returns the torch.library.Library handle."""
    global _LIBRARY
    if _LIBRARY is None:
        _LIBRARY = torch.library.Library("aten", "IMPL")
        _LIBRARY.impl(OP, _autograd_cuda, "AutogradCUDA")
    return _LIBRARY
