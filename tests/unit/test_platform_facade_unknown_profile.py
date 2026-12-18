# 未知 profile 的 facade 错误回归（审阅 2026-12-03 第 1 点）。
#
# 曾回归: 六个 kernel/platform.py 的未知 profile 分支在错误信息里引用
# 未定义名 {title} → 调用方实际得到 NameError, 无法返回预期的
# RuntimeError。修复后错误信息使用模块级 _OP 常量（算子名）。
#
# 本文件在 CPU 即可验证（未知 profile 在平台 backend 导入之前就触发
# KeyError → RuntimeError, 不触碰任何设备栈/依赖）。
from __future__ import annotations

import importlib

import pytest

SIX_OPS = ["linear", "layer_norm", "native_layer_norm",
           "softmax", "_softmax", "gelu"]


@pytest.mark.parametrize("op", SIX_OPS)
def test_unknown_profile_raises_runtimeerror(op):
    """未知 profile 必须得到 RuntimeError（而非 NameError）。"""
    pf = importlib.import_module(f"ops.{op}.kernel.platform")
    with pytest.raises(RuntimeError, match="不支持 profile"):
        pf.get_backend("unknown-profile")


@pytest.mark.parametrize("op", SIX_OPS)
def test_unknown_profile_message_names_operator(op):
    """错误信息必须含算子名与 profile 名、已交付平台列表。"""
    pf = importlib.import_module(f"ops.{op}.kernel.platform")
    with pytest.raises(RuntimeError) as exc_info:
        pf.get_backend("unknown-profile")
    msg = str(exc_info.value)
    assert op in msg, f"错误信息缺算子名: {msg}"
    assert "unknown-profile" in msg
    assert "thead-ppu" in msg and "p800-kunlunxin" in msg
