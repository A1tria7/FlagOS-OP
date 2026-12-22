# P800 kernel 绑定校验与 profile 解析回归（审阅 2026-12-03 第 1/2 点）。
#
# 修复 1（校验错误信息）: 五个 kernel/p800_kunlunxin.py 的 _validate()
# 失败分支曾引用未定义名 {title} → NameError; 修复后使用模块级 _OP。
# 覆盖分支: XMLIR 栈缺失 / 设备类型不符 / dtype 不支持。
#   - meta 设备张量在 CI（无任何厂商栈）即可触发设备分支;
#   - CPU 张量在有栈环境触发设备分支（本机）;
#   - dtype 分支需真实 cuda 张量, 无设备时跳过。
#
# 修复 2（profile 设备覆盖）: 六个 _profile.py 的 p800 分支曾用空环境
# 变量名 os.environ.get("", "cuda:1") → 覆盖永不生效。修复后为各算子
# 显式变量名（<OP>_P800_DEVICE）; 本文件锁定缺省值与覆盖行为。
from __future__ import annotations

import importlib
import os

import pytest
import torch

FIVE_OPS = ["linear", "layer_norm", "native_layer_norm", "softmax", "_softmax"]
SIX_OPS = FIVE_OPS + ["gelu"]


# ── _validate 失败分支（5 算子, CPU/meta 即可覆盖） ─────────────────
@pytest.mark.parametrize("op", FIVE_OPS)
def test_validate_meta_device_raises_runtimeerror(op):
    """非 CUDA 呈现（meta 设备）→ RuntimeError（含算子名, 非 NameError）。"""
    kernel = importlib.import_module(f"ops.{op}.kernel.p800_kunlunxin")
    t = torch.randn(4, 4, device="meta")
    with pytest.raises(RuntimeError) as exc_info:
        kernel._validate([("x", t)])
    msg = str(exc_info.value)
    assert op in msg, f"错误信息缺算子名: {msg}"
    assert "p800-kunlunxin" in msg


@pytest.mark.parametrize("op", FIVE_OPS)
def test_validate_cpu_tensor_raises_runtimeerror(op):
    """CPU 张量（有栈环境触发设备分支; 无栈环境触发栈分支）→ RuntimeError。"""
    kernel = importlib.import_module(f"ops.{op}.kernel.p800_kunlunxin")
    t = torch.randn(4, 4)
    with pytest.raises(RuntimeError, match="绑定实现"):
        kernel._validate([("x", t)])


@pytest.mark.parametrize("op", FIVE_OPS)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="无设备栈")
def test_validate_unsupported_dtype_raises_runtimeerror(op):
    """dtype 分支: 真实设备张量 + 不支持 dtype → RuntimeError（含 op 名）。"""
    kernel = importlib.import_module(f"ops.{op}.kernel.p800_kunlunxin")
    t = torch.zeros(4, 4, device="cuda", dtype=torch.int64)
    with pytest.raises(RuntimeError) as exc_info:
        kernel._validate([("x", t)])
    assert op in str(exc_info.value)
    assert "dtype" in str(exc_info.value)


# ── profile 解析（6 算子: 缺省 + 显式覆盖） ────────────────────────
@pytest.mark.parametrize("op", SIX_OPS)
def test_profile_default_device_cuda1(op):
    """未设置环境变量时缺省 cuda:1（= 物理 XPU2, known-issues #5 规避）。"""
    mod = importlib.import_module(f"ops.{op}._profile")
    var = f"{op.upper()}_P800_DEVICE"
    saved = os.environ.pop(var, None)
    try:
        p = mod.load_profile("p800-kunlunxin")
        assert p.torch_device == "cuda:1"
        assert p.dispatch_key == "AutogradCUDA"
    finally:
        if saved is not None:
            os.environ[var] = saved


@pytest.mark.parametrize("op", SIX_OPS)
def test_profile_env_override_honored(op, monkeypatch):
    """显式变量名覆盖生效（修复前空变量名 → 覆盖永不生效）。"""
    mod = importlib.import_module(f"ops.{op}._profile")
    var = f"{op.upper()}_P800_DEVICE"
    monkeypatch.setenv(var, "cuda:5")
    p = mod.load_profile("p800-kunlunxin")
    assert p.torch_device == "cuda:5"
