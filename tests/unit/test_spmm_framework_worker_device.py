# spmm 框架层用例的子进程沿用父进程设备（issue #88）。
#
# 曾回归: `_run_worker` 起子进程时不传环境，子进程只按 profile 名重解析设备，
# `_profile.py` 对 p800 给出硬编码默认 cuda:1。交接包 `run.py source --device 0`
# 只改写父进程的 profile；单卡可见时 cuda:1 不存在，baseline 子进程非零退出
# （#88 源码回归 spmm framework 1 条 failed；仅导出 SPMM_TEST_DEVICE=cuda:0 即通过）。
#
# 不需要设备，也不真的起子进程：替换 subprocess.run 捕获环境与命令。
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "ops" / "spmm" / "test" / "framework_level.py"
LOCAL_PROFILE = ROOT / "ops" / "spmm" / "_profile.py"


@pytest.fixture
def load(monkeypatch):
    def _load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        # dataclass 解析注解时要能从 sys.modules 找到本模块；测试结束自动还原
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module
    return _load


@pytest.fixture
def captured(load, monkeypatch):
    module = load(SOURCE, "spmm_framework_level_under_test")
    seen = {}

    def fake_run(command, check=True, capture_output=True, text=True, env=None):
        seen["command"], seen["env"], seen["check"] = command, env, check
        return SimpleNamespace(stdout='log line\n{"mode": "baseline", "calls": 0}\n')

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    return module, seen


@pytest.mark.parametrize("name,device", [("p800-kunlunxin", "cuda:0"), ("thead-ppu", "cuda:6"),
                                         ("ascend910", "npu:0")])
def test_worker_inherits_the_selected_device(captured, monkeypatch, name, device):
    module, seen = captured
    monkeypatch.setenv("SPMM_TEST_DEVICE", "cuda:9")  # 外层残留值不得覆盖本次选择
    monkeypatch.setenv("FLAGOS_OP_DISABLE", "1")
    result = module._run_worker(SimpleNamespace(name=name, torch_device=device), "baseline")
    assert result == {"mode": "baseline", "calls": 0}
    assert seen["command"][1:] == [str(SOURCE), name, "baseline"]
    assert seen["env"]["SPMM_TEST_DEVICE"] == device
    assert seen["env"]["FLAGOS_OP_DISABLE"] == "1"  # 其余环境原样保留
    assert seen["check"] is True


def test_standalone_default_is_unchanged(captured, load, monkeypatch):
    """独立运行（未指定设备）时，子进程仍得到 profile 自己解析出的设备。"""
    module, seen = captured
    monkeypatch.delenv("SPMM_TEST_DEVICE", raising=False)
    profile = load(LOCAL_PROFILE, "spmm_local_profile_under_test").load_profile("p800-kunlunxin")
    assert profile.torch_device == "cuda:1"  # `_profile.py` 的硬编码默认保持不变
    module._run_worker(profile, "injected")
    assert seen["env"]["SPMM_TEST_DEVICE"] == "cuda:1"
    assert seen["command"][1:] == [str(SOURCE), "p800-kunlunxin", "injected"]
