"""Real MLU dispatcher and JIT launch checks. Never run inside performance timing."""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch_mlu  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from ops.matmul import register
from ops.matmul.kernel.backends import mlu590 as mlu


def keys():
    return {key: torch._C._dispatch_has_kernel_for_dispatch_key("aten::matmul", key)
            for key in ("AutogradPrivateUse1", "PrivateUse1")}


def main(out):
    assert torch.mlu.device_count() == 1
    torch.manual_seed(20261104)
    a, b = torch.randn(63, 127), torch.randn(65, 127).T
    g = torch.randn(63, 65)
    refs = (a @ b, g @ b.T, a.T @ g)
    count, keys_seen, records = {}, [], {}
    before = keys()
    original = torch.library.Library.impl

    def observe(lib, op, fn, dispatch_key="", *args, **kwargs):
        if lib.ns == "aten" and op == "matmul":
            def observed(*operands):
                keys_seen.append(dispatch_key)
                return fn(*operands)
            return original(lib, op, observed, dispatch_key, *args, **kwargs)
        return original(lib, op, fn, dispatch_key, *args, **kwargs)

    with (patch.object(mlu, "matmul_mlu", wraps=mlu.matmul_mlu) as backend,
          patch.object(mlu._matmul_kernel, "run", wraps=mlu._matmul_kernel.run) as launches,
          patch.object(register, "_matmul_route", wraps=register._matmul_route) as native):
        with patch.object(torch.library.Library, "impl", observe):
            lib = register.register_a1("AutogradPrivateUse1", platform="mlu590", counter=count)
        try:
            active = keys()
            assert all(active.values())
            for mode, ctx in (("grad", nullcontext()), ("no_grad", torch.no_grad()),
                              ("inference_mode", torch.inference_mode())):
                x, y = (t.to("mlu").requires_grad_() for t in (a, b))
                backend.reset_mock()
                native.reset_mock()
                launches.reset_mock()
                keys_seen.clear()
                old = count.get("n", 0)
                with ctx:
                    z = torch.matmul(x, y)
                    values = [z]
                    if mode == "grad":
                        values.extend(torch.autograd.grad(z, (x, y), g.to("mlu")))
                    else:
                        assert not z.requires_grad
                torch.mlu.synchronize()
                errors = []
                for v, r in zip(values, refs):
                    errors.append(float(((v.detach().cpu() - r).abs().max() / r.abs().max()).item()))
                record = dict(key=dict(Counter(keys_seen)), registered=count["n"] - old,
                              backend=backend.call_count, launched=launches.call_count,
                              fallback=native.call_count, relative_errors=errors)
                print(mode, record, flush=True)
                records[mode] = record
                expected = "PrivateUse1" if mode == "inference_mode" else "AutogradPrivateUse1"
                assert keys_seen == [expected] and record["registered"] == 1
                assert backend.call_count == launches.call_count == len(values)
                assert not native.called and max(errors) <= .05
            n = count["n"]
            assert torch.equal(a @ b, refs[0]) and count["n"] == n
            with torch.inference_mode():
                old = launches.call_count
                empty = torch.empty(3, 0, device="mlu") @ torch.empty(0, 7, device="mlu")
                assert not empty.count_nonzero().item() and launches.call_count == old
                assert not native.called
        finally:
            lib._destroy()
    assert keys() == before
    n = count["n"]
    assert (a.to("mlu") @ b.to("mlu")).shape == (63, 65) and count["n"] == n
    with out.open("x") as f:
        json.dump(dict(before=before, active=active, after=keys(), modes=records,
                       cpu_isolated=True, post_destroy_native=True, k0_launches=0), f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
