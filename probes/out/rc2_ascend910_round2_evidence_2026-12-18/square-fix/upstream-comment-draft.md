# Draft comment for flagos-ai/FlagGems#12606 (not posted)

Ascend 910C confirmation for `square` and `square_`, and a fix for `square` that works on a 5.3.5-based build

Environment: Ascend 910C (`Ascend910_9382`), torch 2.10.0+cpu with torch_npu 2.10.0, CANN 9.0.0, Triton 3.5.1, FlagGems 5.3.5. The installed package is a 5.3.5-based build; its `ops/square.py` is byte-identical to tag v5.3.5 (`a7620cc1`). Importing the unmodified v5.3.5 tag source gives the same results, so nothing below depends on local patches.

## What the dispatcher shows on a PrivateUse1 stack

`torch._C._dispatch_dump_table("aten::square")`, before and after `flag_gems.enable()`:

- Before: `AutogradPrivateUse1` and `PrivateUse1` both carry the CompositeImplicitAutograd kernel (`RegisterCompositeImplicitAutograd_0.cpp`).
- After: `PrivateUse1` carries the FlagGems kernel, and `AutogradPrivateUse1` carries the blanket backend fallback that torch_npu registers for every operator (`VariableFallbackKernel.cpp:233`). That fallback only calls through.

So the cause is the one described in #9380. `x.square()` returns a tensor whose `grad_fn` is `CppFunction` with `AccumulateGrad` as its only next node, and `torch.autograd.grad(x.square().mean(), x)` raises "One of the differentiated Tensors appears to not have been used in the graph". `pow(2)`, `x * x`, `mean` and `sum` keep their gradients.

## How it showed up for us

An install check runs a small training step: CSR matmul, `loss = out.square().mean()`, `torch.autograd.grad(loss, (values, rhs))`. With FlagGems registered there is no exception. Both gradients come back as all zeros. On small inputs that empty gradient passes a loose absolute tolerance, so a regression for this class should assert the non-zero count of each gradient, not only the error.

Three more results for the other schemas, with FlagGems registered:

- `square_` on a non-leaf gives the wrong gradient, as in this issue. On a leaf that requires grad it does not raise; it changes the leaf.
- `square.out` with an input that requires grad: ATen raises `pow(): functions with out=... arguments don't support automatic differentiation`. With FlagGems it returns a tensor without `grad_fn` and no error. The values are right.

## A fix for `square` that worked here

Same direction as #7211 and #12604: the entry point records its own node, and it is registered on the Autograd key of the backend only.

```python
class SquareFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        ctx.save_for_backward(A)
        return square_func(A)

    @staticmethod
    def backward(ctx, grad_output):
        (A,) = ctx.saved_tensors
        return grad_output * 2.0 * A


def square(A):
    if torch.is_grad_enabled() and A.requires_grad:
        return SquareFunction.apply(A)
    return square_func(A)
```

and in `_FULL_CONFIG`:

```python
("square", square, None, ("Autograd" + backend_info.dispatch_key,)),
```

Each line below is a fresh process.

| | before | after |
|---|---|---|
| `grad_fn` of `x.square()` | `CppFunction` | `SquareFunctionBackward` |
| `d(x.square().mean())/dx` against `2x/N` | not used in graph | max abs error 1.5e-8 |
| CSR step, dvalues / dRHS max abs error against float64 | 1.57e-3 / 6.06e-3, both all zeros | 9.7e-11 / 3.5e-10, 4/4 and 12/12 non-zero |
| CPU tensor, `d(x.square().mean())/dx` | ATen | ATen, unchanged |
| `use_gems(include=["square"])` | not used in graph | works |

Dropping `square` from the registry also restores the gradient, but on this stack it sends `x.square()` through `pow(x, 2)`, which is the CANN libdevice pow with its known precision deviation: 4.8e-7 on the test input, against 0 for the Triton `x * x`. On Ascend the differentiable implementation is the better choice.

Once `utils/unary_autograd.py` from #12604 lands, `out_of_place(...)` for `square` and `in_place(...)` for `square_` should give the same result with less code. `square.out` needs a decision on inputs that require grad.
