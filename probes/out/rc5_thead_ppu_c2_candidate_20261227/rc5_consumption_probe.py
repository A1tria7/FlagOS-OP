"""rc5 统一候选：三项修复真实消费证据（真机）。"""
import math, torch
import flag_gems, flagos_op
flag_gems.enable()
s = flagos_op.status()
print("companions:", {k: {"state": v["state"], "keys": v["registered_keys"]} for k, v in s.get("autograd_companions", {}).items()})
print("native_fallbacks:", s.get("native_fallbacks"))
dev = "cuda:0"
x = torch.tensor([1.5, -2.5, .75, 2.0], device=dev, requires_grad=True)
out = x.square().mean()
g = torch.autograd.grad(out, (x,))[0]
torch.cuda.synchronize()
node = x.square().grad_fn
print("square: grad_fn=%s | grad==2x/N: %s" % (type(out.grad_fn).__name__, torch.equal(g, 2 * x.detach() / 4)))
sq = x.square()
print("square node: %s -> %s" % (type(sq.grad_fn).__name__, type(sq.grad_fn.next_functions[0][0]).__name__ if sq.grad_fn else None))
print("status after ops: companions=%s" % {k: v["state"] for k, v in flagos_op.status().get("autograd_companions", {}).items()})
inp = torch.tensor([True, False, True], device=dev)
idx = torch.tensor([0, 0, 2], device=dev)
src = torch.tensor([True, True, False], device=dev)
r = inp.clone().index_add_(0, idx, src)
torch.cuda.synchronize()
print("bool index_add_: OK ->", r.tolist())
values = [math.sin(i * .37 + .19) * .1 for i in range(32 * 16)]
w = torch.tensor(values).reshape(32, 16).to(dev).requires_grad_(True)
ids = torch.tensor([[1, 1, 3], [2, 0, 4]], device=dev)
out = torch.nn.functional.embedding(ids, w, padding_idx=0, scale_grad_by_freq=True)
grad = torch.autograd.grad(out.sum(), w)[0]
torch.cuda.synchronize()
good = sum(1 for i in (1, 2, 3, 4) if torch.equal(grad[i], torch.full((16,), 1.0, device=dev)))
print("embedding: pad0_zero=%s | rows1-4==1.0: %d/4 | all_finite=%s" % (
    bool((grad[0] == 0).all()), good, bool(torch.isfinite(grad).all())))
