"""C1：隔离子进程中的 RNN 风格 tanh 状态更新前反向双跑。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
ROOT = OP_DIR.parent.parent
sys.path.insert(0, str(ROOT))

# wt-2026-12-13-fix
# wt <liyanze1560495@hotmail.com>


def _app_forward(device: str, dtype_name: str):
    import torch
    dtype = getattr(torch, dtype_name)
    generator = torch.Generator().manual_seed(20261213)
    x = torch.randn(2, 64, 4096, generator=generator, dtype=torch.float32)
    bias = torch.randn(4096, generator=generator, dtype=torch.float32) * 0.02
    x = x.to(device=device, dtype=dtype).requires_grad_(True)
    bias = bias.to(device=device, dtype=dtype)
    state = torch.tanh(x + bias)
    summary = state.float().mean(dim=-1)
    summary.sum().backward()
    return summary.detach(), x.grad.detach()


def _child(out_path: str, register: bool, device: str,
           dispatch_key: str, platform: str, dtype_name: str) -> None:
    import torch
    calls = 0
    if register:
        import importlib
        reg = importlib.import_module("ops.tanh.register")
        reg.register_a1(dispatch_key, impl="flaggems", platform=platform)
    summary, grad = _app_forward(device, dtype_name)
    if register:
        calls = reg.CALL_COUNT["tanh"]
    torch.save({"summary": summary.cpu(), "grad": grad.cpu()},
               out_path + ".pt")
    Path(out_path).write_text(json.dumps({
        "calls": calls, "dtype": dtype_name,
        "shape": [2, 64, 4096], "backward": True,
    }), encoding="utf-8")


def _run_child(register: bool, profile, dtype_name: str):
    import torch
    with tempfile.TemporaryDirectory() as directory:
        out = os.path.join(directory, "result.json")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", out,
               "--torch-device", profile.torch_device,
               "--dispatch-key", profile.dispatch_key,
               "--platform", profile.name, "--dtype", dtype_name]
        if register:
            cmd.append("--register")
        subprocess.run(cmd, check=True, cwd=str(ROOT), env=os.environ.copy(),
                       timeout=300)
        meta = json.loads(Path(out).read_text(encoding="utf-8"))
        tensors = torch.load(out + ".pt", weights_only=True)
    return meta, tensors


def run(profile):
    import torch
    results = {}
    total_calls = 0
    for dtype_name, atol in (("float16", 1e-3),
                             ("bfloat16", 8e-3),
                             ("float32", 2e-6)):
        _, baseline = _run_child(False, profile, dtype_name)
        meta, plugged = _run_child(True, profile, dtype_name)
        assert meta["calls"] > 0
        torch.testing.assert_close(
            plugged["summary"], baseline["summary"], atol=atol, rtol=atol)
        torch.testing.assert_close(
            plugged["grad"], baseline["grad"], atol=atol, rtol=atol)
        results[dtype_name] = {"calls": meta["calls"], "match": True}
        total_calls += meta["calls"]
    return {
        "ok": True,
        "consumer_type": "subprocess-rnn-state-update",
        "evidence_level": "C1",
        "application_shape": [2, 64, 4096],
        "dtypes": results,
        "calls": total_calls,
        "forward_backward": True,
    }


if __name__ == "__main__":
    if "--child" in sys.argv:
        _child(sys.argv[sys.argv.index("--child") + 1],
               "--register" in sys.argv,
               sys.argv[sys.argv.index("--torch-device") + 1],
               sys.argv[sys.argv.index("--dispatch-key") + 1],
               sys.argv[sys.argv.index("--platform") + 1],
               sys.argv[sys.argv.index("--dtype") + 1])
    else:
        from ops.tanh._profile import load_profile
        print(run(load_profile(sys.argv[1] if len(sys.argv) > 1
                               else "p800-kunlunxin-gems5")))
