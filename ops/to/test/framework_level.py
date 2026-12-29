# 应用层验证: 混合精度 RMSNorm + 线性层前向消费 Tensor.to / .float()，跨进程基线/注入双跑对拍。
#
# Daizijian258 2026-12-25-fix 新增 Ascend 910C aten::to 应用层验证
# # Daizijian258 <Fighter141@users.noreply.github.com>
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

OP_DIR = Path(__file__).resolve().parents[1]
ROOT = OP_DIR.parent.parent
sys.path.insert(0, str(OP_DIR))
sys.path.insert(0, str(ROOT))


def _app_forward(device: str):
    """模拟 LLM 混合精度前向: x.float() 升精度 RMSNorm -> .to(w) 回投半精度 -> 线性层 matmul。"""
    import torch

    torch.manual_seed(20261225)
    n, k = 1024, 256
    x = torch.randn(n, k, dtype=torch.float16, device=device)
    w = torch.randn(k, k, dtype=torch.float16, device=device) * 0.02
    x_fp32 = x.float()                                  # ← 命中 aten::to.dtype
    rms = torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + 1e-5)
    norm_x = (x_fp32 * rms).to(w)                       # ← 命中 aten::to.other
    w_ready = w.to(dtype=torch.float16, copy=False)     # ← 命中 aten::to.dtype_layout 别名路径
    return norm_x @ w_ready


def _app_child(out_path: str, register: bool, device: str) -> None:
    import torch

    if str(device).startswith("npu"):
        import torch_npu  # noqa: F401
    lib = None
    if register:
        import register as reg

        lib = reg.register_a1("AutogradPrivateUse1")
    y = _app_forward(device)
    calls = None
    if register:
        import register as reg

        calls = reg.CALL_COUNT["to"]
    y_cpu = y.detach().cpu()
    if lib is not None and hasattr(lib, "_destroy"):
        lib._destroy()
    torch.save(y_cpu, out_path + ".pt")
    Path(out_path).write_text(
        json.dumps({"sum": float(y_cpu.float().sum().item()), "calls": calls})
    )


def _run_child(register: bool, device: str):
    import torch

    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "child.json")
        env = os.environ.copy()
        env["A1_TO_COUNT_FILE"] = os.path.join(d, "counts.json")
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", out, "--device", device]
        if register:
            cmd.append("--register")
        subprocess.run(cmd, check=True, env=env, cwd=str(ROOT))
        meta = json.loads(Path(out).read_text())
        tensor = torch.load(out + ".pt")
    return meta, tensor


def run(profile):
    dev = profile.torch_device
    base_meta, base_t = _run_child(register=False, device=dev)
    plug_meta, plug_t = _run_child(register=True, device=dev)

    calls = plug_meta.get("calls") or 0
    assert calls >= 3, f"应用层未充分命中 aten::to 各重载: calls={calls}"
    output_match = bool(base_t.shape == plug_t.shape and (base_t - plug_t).abs().max() == 0)
    assert output_match, f"注册前后应用输出不一致: sum {base_meta['sum']} vs {plug_meta['sum']}"

    return {
        "ok": True,
        "engine": "subprocess-app-fallback (等价 torch API)",
        "calls": calls,
        "output_match": output_match,
    }


if __name__ == "__main__":
    if "--child" in sys.argv:
        i = sys.argv.index("--child")
        j = sys.argv.index("--device")
        _app_child(sys.argv[i + 1], "--register" in sys.argv, sys.argv[j + 1])
    else:
        from common.device import load_profile

        print(run(load_profile(sys.argv[1] if len(sys.argv) > 1 else "ascend910")))
