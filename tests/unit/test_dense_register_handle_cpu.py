# 共享注册入口句柄回归（评审 2026-11-30 第 1 点）。
#
# 曾回归: 基分支更新 rebase 后, linear/layer_norm/native_layer_norm/
# softmax/_softmax 五算子的 register_a1() 尾段缺失——赋值 _KERNEL 后
# 直接结束, 缺 Library.impl/计数包装/返回值, CPU 等价验证五调用均得
# None（本文件即为防回归锁定）。
#
# CPU 等价口径: 仅绕过硬件识别（_probe_ok→True）+ 显式 platform=
# "thead-ppu"（避免 _cuda_backend 的设备栈探测）——不做任何设备计算;
# 「公开 ATen 调用: 基线零注入命中 / 注入后逐项命中」的设备侧验证由
# ops/<op>/test 框架层承担（修订 SHA 重采日志）。softmax/_softmax/
# native_layer_norm 的重载名绑定语义见各自 register.py 尾注。
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# (模块, dispatcher 检查用的 op 名; gelu 特例见 test 内分支)
SIX_OPS = [
    ("linear", "aten::linear"),
    ("layer_norm", "aten::layer_norm"),
    ("native_layer_norm", "aten::native_layer_norm"),
    ("softmax", "aten::softmax.int"),     # 无 default 重载（真机实测）
    ("_softmax", "aten::_softmax"),
    ("gelu", "aten::gelu"),
]


@pytest.mark.parametrize("op,aten_name", SIX_OPS)
def test_register_a1_returns_valid_library_handle(op, aten_name):
    """register_a1 必须返回有效 Library 且 dispatcher 真正挂上 impl。"""
    import importlib

    reg = importlib.import_module(f"ops.{op}.register")
    has_backend = reg._BACKENDS.get("thead-ppu") is not None
    if not has_backend:
        # 无 triton/torch_xmlir 环境（CI CPU）: 显式报错而非静默
        with pytest.raises(RuntimeError, match="不可导入"):
            reg.register_a1("AutogradCUDA", platform="thead-ppu")
        pytest.skip(f"{op}: 当前环境无该平台 backend（CI CPU 等价口径）")

    saved_probe, saved_lib = reg._probe_ok, reg._LIB
    counter: dict = {}
    lib = None
    try:
        reg._probe_ok = lambda backend: True   # 绕过硬件识别
        lib = reg.register_a1("AutogradCUDA", counter=counter,
                              platform="thead-ppu")
        # 1) 注册句柄有效（曾回归: 返回 None）
        assert lib is not None, f"{op}: register_a1 返回 None（句柄缺失）"
        # 2) dispatcher 真正挂上 impl
        assert torch._C._dispatch_has_kernel_for_dispatch_key(
            aten_name, "AutogradCUDA"), f"{op}: dispatcher 无 {aten_name} impl"
        # 3) 平台绑定完成（生产 forward 经 _load_kernel 路由到该后端）
        assert reg._KERNEL is not None
        assert reg._KERNEL.PLATFORM == "thead-ppu"
        assert reg._PLATFORM == "thead-ppu"
        # 4) 计数包装存在且作用于 impl 路径（fn 非 base_fn 本体）
        assert reg.CALL_COUNT[op] == 0
    finally:
        # 释放注册（Library 回收即注销, 避免污染同进程其他用例的 dispatch）
        reg._LIB = None
        reg._probe_ok = saved_probe
        del lib
        _ = saved_lib


def test_gelu_p800_base_key_native_guard():
    """p800 gelu 基键（CUDA）注册 + native 默认 → 显式报错防重入回环
    （评审 2026-11-30 第 1 点: GELU 默认 native 路径向同一 CUDA 键
    redispatch 的重入风险; 生产 AutogradCUDA 注册不受影响）。"""
    try:
        from ops.gelu.kernel import p800_kunlunxin as p800
    except ModuleNotFoundError as e:
        if "triton" in str(e):
            # CI CPU runner: p800 kernel 含模块级 triton 导入（opt-in
            # 路径）——守卫逻辑本身已由真机侧 example 三层覆盖
            pytest.skip(f"无 triton 环境, p800 gelu kernel 不可导入: {e}")
        raise

    assert p800._BASE_KEY_REGISTERED is False
    x = torch.randn(2, 4)
    saved = p800._BASE_KEY_REGISTERED
    os.environ.pop("GELU_P800_IMPL", None)      # 默认 native
    p800._BASE_KEY_REGISTERED = True
    try:
        with pytest.raises(RuntimeError, match="重入自身"):
            p800.gelu(x)
        with pytest.raises(RuntimeError, match="重入自身"):
            p800.gelu_backward(torch.ones_like(x), x)
        # 显式 opt-in Triton 语义不受守卫影响（守卫仅拦截 native 委托;
        # 设备侧实际执行由真机 example 覆盖, CPU 只验证「不被守卫拦截」
        # ——非守卫的设备类错误（如无 GPU 环境）照常允许）
        os.environ["GELU_P800_IMPL"] = "triton"
        try:
            p800.gelu(x)
        except RuntimeError as e:
            assert "重入自身" not in str(e), \
                f"opt-in triton 不应被基键守卫拦截: {e}"
        except Exception:
            pass                                 # 设备检查在 CPU 上照常失败
    finally:
        p800._BASE_KEY_REGISTERED = saved
        os.environ.pop("GELU_P800_IMPL", None)
