"""Apply the differentiable non-inplace aten::square fix to one isolated FlagGems tree.

Usage: python3 apply_square_fix.py <flag_gems package dir>
Only the given copy is modified; shared site-packages are never touched.

Registration follows the direction of flagos-ai/FlagGems#7211 and #12604: the entry
point records its own node, and it is registered on the Autograd key of this backend
only (the generic Autograd key would be hit by the tensors of every backend).
"""
import sys
from pathlib import Path

pkg = Path(sys.argv[1]).resolve()
square_py, init_py = pkg / "ops" / "square.py", pkg / "__init__.py"
assert "site-packages" not in str(pkg), "refusing to modify a shared site-packages tree"

src = square_py.read_text()
old_imports = "import logging\n\nimport triton\n\nfrom flag_gems.utils import pointwise_dynamic\n"
new_imports = "import logging\n\nimport torch\nimport triton\n\nfrom flag_gems.utils import pointwise_dynamic\n"
old_fn = "def square(A):\n    logger.debug(\"GEMS SQUARE\")\n    return square_func(A)\n"
new_fn = '''class SquareFunction(torch.autograd.Function):
    """Non-inplace square with its own node: d(x * x) / dx = 2x."""

    @staticmethod
    def forward(ctx, A):
        ctx.save_for_backward(A)
        return square_func(A)

    @staticmethod
    def backward(ctx, grad_output):
        (A,) = ctx.saved_tensors
        return grad_output * 2.0 * A


def square(A):
    logger.debug("GEMS SQUARE")
    if torch.is_grad_enabled() and A.requires_grad:
        return SquareFunction.apply(A)
    return square_func(A)
'''
old_entry = '    ("square", square),\n'
new_entry = '    ("square", square, None, ("Autograd" + backend_info.dispatch_key,)),\n'
assert src.count(old_imports) == 1 and src.count(old_fn) == 1
init = init_py.read_text()
assert init.count(old_entry) == 1, "__init__.py entry"
assert "backend_info = runtime.device" in init and init.index("backend_info = runtime.device") < init.index('_FULL_CONFIG = (')
square_py.write_text(src.replace(old_imports, new_imports).replace(old_fn, new_fn))
init_py.write_text(init.replace(old_entry, new_entry))
print("patched", square_py, "and", init_py)
