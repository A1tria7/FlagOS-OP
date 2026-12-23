"""CPU-only checks for the matmul package and backend dependency boundary."""
# tyf-2026-10-23-fix
# tyf <tyanfeng@mail.ustc.edu.cn>
import importlib
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

OP_DIR = Path(__file__).resolve().parents[1]
ROOT = OP_DIR.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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


def _check_ascend(entry):
    """One real dispatcher lifecycle per child. Only the availability probe is simulated."""
    import json
    import os
    import runpy
    import torch
    from common import ascend_dense
    from ops.matmul import register

    def matrix():
        return {k: torch._C._dispatch_has_kernel_for_dispatch_key("aten::matmul", k)
                for k in ("PrivateUse1", "AutogradPrivateUse1")}

    before = matrix()
    assert not any(before.values()), before
    with patch.object(ascend_dense, "has_ascend_stack", return_value=True):
        from ops.matmul.kernel.backends import ascend910
        if entry == "public":
            sys.path.insert(0, str(ROOT / "injection"))
            os.environ.pop("A1_DISPATCH_KEY", None)
            os.environ.update(FLAGOS_A1_ATEN_INJECT="1", FLAGOS_A1_OPS="matmul",
                              A1_PLATFORM="ascend910", FLAGOS_TEMPLATES_ROOT=str(ROOT))
            runpy.run_path(str(ROOT / "injection/sitecustomize.py"))
            import a1_aten_ops
            lib, = a1_aten_ops._HELD_LIBS
        else:
            lib = register.register_a1(entry, platform="ascend910")
        try:
            active = matrix()
            assert (torch.ones(2) @ torch.ones(2)).item() == 2
        finally:
            lib._destroy()
        after = matrix()
        print(json.dumps(dict(entry=entry, pid=os.getpid(), torch=torch.__version__,
                              before=before, active=active, after=after)), flush=True)
        assert after == before and all(active.values()), active
        if entry != "public":
            for key in before:
                single = register.register_a1(key, platform="ascend910", include_inference=False)
                try:
                    assert matrix() == {k: k == key for k in before}
                finally:
                    single._destroy()
                assert matrix() == before
            direct, backward, _ = register._implementation("PrivateUse1", "ascend910", None)
            assert direct is ascend910.matmul_ascend_direct and backward is None
            train, backward, _ = register._implementation("AutogradPrivateUse1", "ascend910", None)
            assert train is ascend910.matmul_ascend and backward is ascend910.matmul_backward_ascend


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


def _check_platform_lifecycle():
    import torch
    from ops.matmul import register
    from ops.matmul.kernel.backends import biren, thead_ppu

    def keys():
        return {k for k in ("CUDA", "AutogradCUDA", "PrivateUse1", "AutogradPrivateUse1")
                if torch._C._dispatch_has_kernel_for_dispatch_key("aten::matmul", k)}

    def exercise(entry, expected, **options):
        before, counter = keys(), {}
        lib = register.register_a1(entry, counter=counter, **options)
        try:
            assert keys() == before | expected
            assert (torch.ones(2) @ torch.ones(2)).item() == 2 and not counter
        finally:
            lib._destroy()
        assert keys() == before

    with patch.object(register.backends, "probe_ok", return_value=True):
        for key in ("AutogradCUDA", "CUDA"):
            exercise(key, {key}, platform="thead-ppu", impl="native")
            fn, backward, _ = register._implementation(key, "thead_ppu", "native")
            if key == "CUDA":
                assert fn is thead_ppu.matmul_ppu_direct and backward is None
            else:
                assert fn is thead_ppu.matmul_ppu and callable(backward)
        dual = {"PrivateUse1", "AutogradPrivateUse1"}
        for options in (dict(backend="torch"), dict(impl="backend"), dict(impl="native")):
            exercise("AutogradPrivateUse1", dual, platform="biren-c2-vllm", **options)
        exercise("PrivateUse1", {"PrivateUse1"}, platform="biren", backend="torch")
        assert register._implementation("AutogradPrivateUse1", "biren", "torch")[:2] == (
            biren.matmul_biren, biren.matmul_backward_biren)
        with TestCase().assertRaisesRegex(ValueError, "biren"):
            register.register_a1("PrivateUse1", platform="biren", backend="triton")
        with TestCase().assertRaisesRegex(ValueError, "conflicting"):
            register.register_a1("PrivateUse1", platform="biren", backend="torch", impl="native")
        # CPU installations need not include Triton. No simulated kernel may run.
        def unavailable(*args):
            raise AssertionError("MLU kernel invoked on CPU")

        mlu = SimpleNamespace(matmul_mlu=unavailable, matmul_backward_mlu=unavailable,
                              supports=unavailable)
        with patch.object(register.backends, "load_backend", return_value=mlu) as load:
            exercise("AutogradPrivateUse1", dual, platform="mlu590", impl="triton")
            load.assert_called_with("mlu590")
            exercise("AutogradPrivateUse1", {"AutogradPrivateUse1"}, platform="cambricon",
                     include_inference=False)
    print("[matmul] CPU PPU, Biren and MLU dispatcher lifecycle PASS")


def _check_p800_dispatcher():
    import torch
    from ops.matmul import register
    from ops.matmul._profile import load_profile

    def kernels():
        return {key for key in ("CUDA", "AutogradCUDA")
                if torch._C._dispatch_has_kernel_for_dispatch_key("aten::matmul", key)}

    def unavailable(*args):
        raise AssertionError("CPU isolation failed")

    hardware = SimpleNamespace(matmul_p800=unavailable, matmul_backward_p800=unavailable,
                               supports=unavailable)
    assert not kernels(), "P800 lifecycle test needs unregistered CUDA keys"
    with patch.object(register.backends, "probe_ok", side_effect=lambda name: name == "p800_kunlunxin"), \
            patch.object(register.backends, "load_backend", return_value=hardware) as load:
        for platform in ("p800-kunlunxin", "p800-kunlunxin-gems5"):
            profile = load_profile(platform)
            assert profile.dispatch_key == "AutogradCUDA"
            assert register._backend_for(profile.dispatch_key, platform) == "p800_kunlunxin"
        for options, expected in (
            ({}, {"AutogradCUDA", "CUDA"}),
            (dict(platform="p800-kunlunxin", include_inference=False,
                  backend="triton"), {"AutogradCUDA"}),
            (dict(platform="p800-kunlunxin-gems5", dispatch_key="CUDA",
                  impl="triton"), {"CUDA"}),
            (dict(platform="p800-kunlunxin-gems5", impl="backend"), {"AutogradCUDA", "CUDA"}),
        ):
            counter = {"n": 0}
            lib = register.register_a1(counter=counter, **options)
            try:
                load.assert_called_with("p800_kunlunxin")
                assert kernels() == expected
                assert lib is register._LIB
                assert (torch.ones(2) @ torch.ones(2)).item() == 2 and counter["n"] == 0
            finally:
                lib._destroy()
            assert not kernels()
        with TestCase().assertRaisesRegex(ValueError, "conflicting"):
            register.register_a1(backend="torch", impl="triton")
        assert not kernels()


def _check_p800_audit():
    from ops.matmul.test.real_model import audit_hits

    run = {"driver_pid": 1, "started_at_unix": 10, "finished_at_unix": 20,
           "engine_config": {"tensor_parallel_size": 2}}
    frame = {"file": "/vllm/model_executor/models/gemma3n.py", "function": "predict"}
    hit = {"pid": 2, "stack": [frame], "op": "aten::matmul", "dispatch_key": "CUDA",
           "inference": True, "backend": "triton", "started_at": 12, "finished_at": 13,
           "inputs": [{"dtype": "torch.bfloat16", "device": "cuda:0",
                       "shape": [3, 256, 4], "stride": [1024, 4, 1]},
                      {"dtype": "torch.bfloat16", "device": "cuda:0",
                       "shape": [3, 4, 4], "stride": [16, 1, 4]}],
           "output_shape": [3, 256, 4]}
    peer = dict(hit, pid=3, inputs=[dict(t, device="cuda:1") for t in hit["inputs"]])

    def audit(records, maps=None):
        return audit_hits(records, run, {2, 3}, "CUDA", "triton", p800=True,
                          worker_device_maps=maps)

    assert audit([hit, peer])["completed_model_calls"] == 2
    local_peer = dict(hit, pid=3)
    maps = {2: {"cuda:0": 4}, 3: {"cuda:0": 7}}
    result = audit([hit, local_peer], maps)
    assert [w["physical_device"] for w in result["worker_devices"]] == [4, 7]
    with TestCase().assertRaisesRegex(ValueError, "share a device"):
        audit([hit, local_peer])
    with TestCase().assertRaisesRegex(ValueError, "share a device"):
        audit([hit, peer], {2: {"cuda:0": 4}, 3: {"cuda:1": 4}})
    with TestCase().assertRaisesRegex(ValueError, "physical device mapping"):
        audit([hit, local_peer], {2: maps[2]})
    with TestCase().assertRaisesRegex(ValueError, "changed logical device"):
        audit([hit, dict(peer, pid=2), peer])
    for function in ("_profile_run", "profile_run", "profiling", "_dummy_run",
                     "dummy_run", "warmup", "warm_up_model"):
        with TestCase().assertRaisesRegex(ValueError, "startup calls"):
            audit([dict(hit, stack=[frame, dict(frame, function=function)]), peer])
    normal = dict(hit, stack=[frame, dict(frame, function="profiled_forward")])
    assert audit([normal, peer])["passed"]
    for change in (dict(pid=1), dict(pid=4), dict(dispatch_key="AutogradCUDA"),
                   dict(backend="native"), dict(inference=False), dict(started_at=9),
                   dict(inputs=[hit["inputs"][0], peer["inputs"][1]]),
                   dict(stack=[dict(frame, function="forward")])):
        with TestCase().assertRaises(ValueError):
            audit([dict(hit, **change), peer])
    with TestCase().assertRaises(ValueError):
        audit([hit])


def _check_biren_audit():
    from unittest import TestCase
    from ops.matmul.test.biren_c2 import validate_engine
    from ops.matmul.test.real_model import audit_hits

    info = dict(impl_requested="native", impl_applied=True, counter_passed=True)
    run = dict(engine_mode="in-process-v1", driver_pid=2,
               device_count=1, engine=dict(pid=2, client="InprocClient", core="EngineCore",
                                           executor="UniProcExecutor"),
               engine_config=dict(dtype="bfloat16", tensor_parallel_size=1),
               before=dict(pid=2, count=8, info=info), after=dict(pid=2, count=9, info=info),
               results=[dict(prompt_token_ids=[2], output_token_ids=[1, 2, 3, 4])],
               started_at_unix=10, finished_at_unix=12)
    frame = dict(file="/pkg/vllm/model_executor/models/gemma3n.py", function="predict")
    stack = [dict(file="/pkg/vllm/v1/engine/core.py", function="step"),
             dict(file="/pkg/vllm_br/worker/model_runner.py", function="execute_model"), frame]
    x = dict(shape=[1, 4, 4], stride=[16, 4, 1], device="supa:0", dtype="torch.bfloat16")
    hit = dict(pid=2, op="aten::matmul", inputs=[x, x], output_shape=x["shape"],
               dispatch_key="PrivateUse1", backend="native", inference=True,
               implementation="kernel.backends.biren.matmul_biren", stack=stack,
               vendor_mm=1, fallback=None,
               started_at=10.1, finished_at=10.2)

    def audit(records):
        return audit_hits(records, run, set(), "PrivateUse1", "native", biren=True)

    validate_engine(run, True, [[2]])
    assert audit([hit])["completed_model_calls"] == 1
    for change in (dict(pid=3), dict(started_at=9), dict(dispatch_key="AutogradPrivateUse1"),
                   dict(backend="backend"), dict(implementation="torch.matmul"),
                   dict(vendor_mm=0), dict(fallback="aten"),
                   dict(inputs=[x, dict(x, device="cpu")]), dict(stack=stack[1:]),
                   dict(stack=[frame]), dict(stack=stack + [dict(frame, function="warmup")])):
        with TestCase().assertRaises(ValueError):
            audit([dict(hit, **change)])
    for records in ([], [hit, hit]):
        with TestCase().assertRaises(ValueError):
            audit(records)
    for results in ([], run["results"] * 2, [dict(run["results"][0], output_token_ids=[])]):
        with TestCase().assertRaises(ValueError):
            validate_engine(dict(run, results=results), True, [[2]])
    with TestCase().assertRaises(ValueError):
        validate_engine(run, False, [[2]])
    print("[matmul] CPU Biren in-process C2 audit and negative cases PASS")


def run():
    # Isolate ATen registration and import state between the two entry points.
    for mode in ("package", "standalone", "PrivateUse1", "AutogradPrivateUse1", "public"):
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), mode],
                       cwd=ROOT, check=True, timeout=60)
    _check_backend_selection()
    _check_platform_lifecycle()
    _check_p800_dispatcher()
    _check_p800_audit()
    _check_biren_audit()
    print("[matmul] CPU P800 dispatcher lifecycle and C2 audit PASS")
    print("[matmul] CPU backend selection PASS")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] in ("PrivateUse1", "AutogradPrivateUse1", "public"):
            _check_ascend(sys.argv[1])
        else:
            _check_registration(sys.argv[1])
    else:
        raise SystemExit(run())
