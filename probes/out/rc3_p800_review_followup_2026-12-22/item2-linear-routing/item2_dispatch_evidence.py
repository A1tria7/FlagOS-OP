"""Dispatch-table and full-error evidence for issue #88 item 2 (linear on P800). One process."""
import json, sys
import torch, torch_xmlir
torch.cuda.set_device(0)


def keys(op):
    table = torch._C._dispatch_dump_table(op)
    return sorted({line.split(":")[0].strip() for line in table.splitlines() if line.strip()})


out = {"torch": torch.__version__, "xmlir": dict(getattr(torch_xmlir, "__version__", {}) or {})}
out["aten::linear keys (native)"] = keys("aten::linear")
out["aten::linear_backward keys (native)"] = keys("aten::linear_backward")
x = torch.randn(2, 8, device="cuda"); w = torch.randn(4, 8, device="cuda"); b = torch.randn(4, device="cuda")
xg, wg, bg = (t.clone().requires_grad_() for t in (x, w, b))
import flag_gems, flagos_op
flag_gems.only_enable(include=["linear"])
out["aten::linear keys (only_enable linear)"] = keys("aten::linear")
out["registration policy"] = {k: v for k, v in (flagos_op.status().get("operators", {}).get("linear", {}) or {}).items()
                              if k in ("state", "hits", "registered_keys", "registration")}
try:
    o = torch.ops.aten.linear.default(xg, wg, bg)
    torch.autograd.grad(o.square().sum(), (xg, wg, bg))
    out["grads"] = "OK"
except Exception as exc:
    import traceback
    out["grads"] = {"type": type(exc).__name__, "message": str(exc).strip().splitlines()[0], "traceback_tail": traceback.format_exc().strip().splitlines()[-14:]}
print("ITEM2_DISPATCH=" + json.dumps(out, ensure_ascii=False))
