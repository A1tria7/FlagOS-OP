"""Diagnostic for issue #88 item 3 (CSR SpMM backward on P800 / XMLIR 1.0.0.1).

Runs with the UNMODIFIED RC3 wheel installed (the candidate's CSR SpMM is reached through
flag_gems.use_gems(include=["spmm"]) and torch.sparse.mm, i.e. the acceptance consumer's
"small CSR training step"). Three parts, each BEFORE and AFTER an optional compatibility
path (``--with-compat``):

  1. pure stack: autograd.grad(sum(sparse.values() ** 2), values)  -- no candidate code
  2. three-way gradients of the CSR training step: only RHS / only values / both
  3. out, loss, dvalues, dRHS against an fp64 CPU dense reference

Root cause being located: the leaf ``values`` gradient flows through PyTorch's own
SparseCompressedTensorBackward0 formula -> aten.sparse_mask -> XMLIR bool index_add_
(NOT IMPLEMENTED at aten_capture/eager_customized/index_add.cpp:214). The candidate's own
forward / backward statements run when called directly.

Usage: item3_spmm_backward.py [--with-compat]     (prints one JSON document)
"""
import argparse
import json
import math

import torch
import torch_xmlir  # noqa: F401  vendor extension first

ap = argparse.ArgumentParser()
ap.add_argument("--with-compat", action="store_true")
args = ap.parse_args()
torch.cuda.set_device(0)
DEV = "cuda:0"


# ----------------------------------------------------------------------------- compat path
def install_csr_constructor_autograd_compat():
    """The standalone module kept next to this script is the single source of truth."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "p800_csr_constructor_autograd_compat", Path(__file__).resolve().parent / "p800_csr_constructor_autograd_compat.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.install()


# ----------------------------------------------------------------------------- helpers
def attempt(label, fn):
    try:
        value = fn()
        torch.cuda.synchronize()
        return {"label": label, "ok": True, "value": value}
    except BaseException as exc:  # noqa: BLE001
        text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        return {"label": label, "ok": False, "error": f"{type(exc).__name__}: {text[:200]}"}


CROW = [0, 2, 3, 4]
COL = [0, 2, 1, 2]
VALUES = [.2, -.3, .4, .5]


def dense_reference():
    """fp64 CPU oracle of the CSR training step."""
    rows = torch.tensor([0, 0, 1, 2], dtype=torch.int64)
    col = torch.tensor(COL, dtype=torch.int64)
    values = torch.tensor(VALUES, dtype=torch.float64, requires_grad=True)
    rhs = torch.tensor([math.sin(i * .37 + .19) * .1 for i in range(12)], dtype=torch.float64).reshape(3, 4).requires_grad_()
    dense = torch.zeros(3, 3, dtype=torch.float64).index_put((rows, col), values)
    out = dense @ rhs
    loss = out.square().mean()
    dvalues, drhs = torch.autograd.grad(loss, (values, rhs))
    return {"out": out.detach(), "loss": loss.detach(), "dvalues": dvalues, "dRHS": drhs}


def csr_step_inputs():
    crow = torch.tensor(CROW, dtype=torch.int64, device=DEV)
    col = torch.tensor(COL, dtype=torch.int64, device=DEV)
    values = torch.tensor(VALUES, device=DEV, requires_grad=True)
    rhs = torch.tensor([math.sin(i * .37 + .19) * .1 for i in range(12)], device=DEV).reshape(3, 4).requires_grad_()
    sparse = torch.sparse_csr_tensor(crow, col, values, size=(3, 3), device=DEV)
    return sparse, values, rhs


def errs(own, ref):
    return {k: float((own[k].detach().double().cpu() - ref[k]).abs().max()) for k in own}


result = {"compat": bool(args.with_compat), "torch": torch.__version__,
          "xmlir": dict(getattr(torch_xmlir, "__version__", {}) or {})}
if args.with_compat:
    install_csr_constructor_autograd_compat()

# 1) pure stack
def pure_stack():
    values = torch.tensor(VALUES, device=DEV, requires_grad=True)
    sparse = torch.sparse_csr_tensor(torch.tensor(CROW, dtype=torch.int64, device=DEV),
                                     torch.tensor(COL, dtype=torch.int64, device=DEV), values, size=(3, 3), device=DEV)
    grad = torch.autograd.grad(sparse.values().square().sum(), (values,))[0]
    return {"max_abs_err_vs_2values": float((grad - 2 * values.detach()).abs().max())}

r = attempt("pure-stack autograd.grad(sum(sparse.values()**2), values)", pure_stack)
result["pure_stack"] = r

# 2) + 3) CSR small training step through the candidate (installed wheel)
import flag_gems  # noqa: E402
import flagos_op  # noqa: E402

ref = dense_reference()
result["reference"] = {k: [round(float(v), 6) for v in ref[k].reshape(-1).tolist()[:4]] for k in ref}
result["steps"] = {}
for name, leaves in (("only_rhs", ("rhs",)), ("only_values", ("values",)), ("both", ("values", "rhs"))):
    with flag_gems.use_gems(include=["spmm"]):
        sparse, values, rhs = csr_step_inputs()
        out = torch.sparse.mm(sparse, rhs)
        loss = out.square().mean()
        rec = {"forward_hits": flagos_op.status()["operators"]["_sparse_mm"]["hits"]}
        rec["out"] = {"max_abs_err": errs({"out": out}, ref)["out"]}
        rec["loss"] = {"max_abs_err": errs({"loss": loss}, ref)["loss"]}
        rec["grad"] = attempt("torch.autograd.grad(loss, " + "(" + ", ".join(leaves) + ")" + ")",
                              lambda leaves=leaves: torch.autograd.grad(loss, tuple(g for g, n in ((values, "values"), (rhs, "rhs")) if n in leaves)))
        if rec["grad"]["ok"]:
            grads = rec["grad"].pop("value")
            own = dict(zip(leaves, grads))
            # gradient names of the step -> reference keys
            rec["grad"]["errors"] = {k: errs({{"values": "dvalues", "rhs": "dRHS"}[k]: v}, ref)[{"values": "dvalues", "rhs": "dRHS"}[k]]
                                     for k, v in own.items()}
    result["steps"][name] = rec
    del sparse, values, rhs, out, loss
print("ITEM3_RESULT=" + json.dumps(result, ensure_ascii=False))
