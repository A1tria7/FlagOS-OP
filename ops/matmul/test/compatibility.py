"""CPU-only checks for the matmul package and backend dependency boundary."""
# tyf-2026-10-23-fix
# tyf <tyanfeng@mail.ustc.edu.cn>
import importlib
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

OP_DIR = Path(__file__).resolve().parents[1]
ROOT = OP_DIR.parent.parent


class _NoHardwareImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'triton', 'flag_gems', 'torch_xmlir'}:
            raise ModuleNotFoundError('blocked hardware dependency: ' + fullname)


def _check_registration(mode):
    import torch

    sys.meta_path.insert(0, _NoHardwareImports())
    if mode == "standalone":
        sys.path.insert(0, str(OP_DIR))
        module = importlib.import_module("register")
    else:
        sys.path.insert(0, str(ROOT))
        module = importlib.import_module("ops.matmul")
    assert callable(module.register_a1)
    assert {"triton", "flag_gems", "torch_xmlir"}.isdisjoint(sys.modules)

    # Compute the PyTorch reference before overriding the CPU Autograd key.
    torch.manual_seed(7)
    a = torch.randn(2, 1, 3, 4, requires_grad=True)
    b = torch.randn(1, 5, 4, 6, requires_grad=True)
    expected = torch.matmul(a, b)
    grad = torch.randn_like(expected)
    expected_grads = torch.autograd.grad(expected, (a, b), grad)
    counter = {}
    lib = module.register_a1("AutogradCPU", counter=counter, backend="torch")
    try:
        out = torch.matmul(a, b)
        torch.testing.assert_close(out, expected)
        actual_grads = torch.autograd.grad(out, (a, b), grad)
        for actual, reference in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual, reference)
        assert counter["n"] == counter["forward"] == 1
    finally:
        lib._destroy()
    torch.testing.assert_close(torch.matmul(a, b), expected)
    assert counter["n"] == 1

    try:
        module.register_a1("AutogradCPU", backend="triton")
    except ModuleNotFoundError as exc:
        assert "blocked hardware dependency: triton" in str(exc), str(exc)
    else:
        raise AssertionError("Triton backend ignored missing dependency")
    print(f"[matmul] CPU {mode} registration and broadcast gradients PASS")


def _check_backend_selection():
    from ops.matmul import register

    assert register._backend_for("AutogradPrivateUse1", "mlu590") == "mlu590"
    assert register._backend_for("AutogradPrivateUse1", "cambricon") == "mlu590"
    assert register._backend_for("AutogradPrivateUse1", "biren") == "biren"
    assert register._backend_for("AutogradPrivateUse1", "biren166m") == "biren"
    selected = "p800_kunlunxin"
    with patch.object(register.backends, "probe_ok", side_effect=lambda name: name == selected):
        for key in ("CUDA", "AutogradCUDA"):
            assert register._backend_for(key) == "p800_kunlunxin"
            assert register._backend_for(key, "p800-kunlunxin-gems5") == "p800_kunlunxin"
            assert register._backend_for(key, "thead-ppu-c2") == "thead_ppu"
        selected = "thead_ppu"
        assert register._backend_for("AutogradCUDA") == "thead_ppu"
        selected = None
        try:
            register._backend_for("AutogradCUDA")
        except RuntimeError as exc:
            assert "no matmul backend" in str(exc), str(exc)
        else:
            raise AssertionError("autodetect accepted a missing matmul backend")


def run():
    # Isolate ATen registration and import state between the two entry points.
    for mode in ("package", "standalone"):
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), mode],
                       cwd=ROOT, check=True, timeout=60)
    _check_backend_selection()
    print("[matmul] CPU backend selection PASS")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        _check_registration(sys.argv[1])
    else:
        raise SystemExit(run())
