"""issue #86 / PR #92 回归（CPU）：embedding kernel 结果字段 max_err 的聚合。

前向、反向最大误差分别较大时，max_err 都必须跟随较大的一侧；分项误差、用例
计数和源码回归判定接受的契约键不能丢。
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
KERNEL_TEST = ROOT / "ops" / "embedding" / "test" / "kernel_level.py"
CONTRACT_KEYS = {"max_err", "max_rel_err", "checks", "cases", "sentinel"}


def _load_kernel_test():
    spec = importlib.util.spec_from_file_location("embedding_kernel_level_cpu", KERNEL_TEST)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "forward,backward,expected",
    [
        (0.0, 3.5e-07, 3.5e-07),
        (2.5e-06, 0.0, 2.5e-06),
        (1.25e-06, 1.25e-06, 1.25e-06),
        (0.0, 0.0, 0.0),
        (3.0e-05, 2.9e-05, 3.0e-05),
        (2.9e-05, 3.0e-05, 3.0e-05),
    ],
    ids=["backward-larger", "forward-larger", "equal", "both-zero",
         "close-forward-larger", "close-backward-larger"],
)
def test_max_err_follows_larger_direction(forward, backward, expected):
    result = _load_kernel_test()._result(forward, backward, 0.5)
    assert result["max_err"] == pytest.approx(expected), result
    assert result["max_err"] >= max(forward, backward) - 1e-12


def test_result_keeps_itemized_fields_and_contract_key():
    result = _load_kernel_test()._result(1.0, 2.0, 0.5)
    assert result["ok"] is True
    assert result["max_err"] == 2.0
    assert result["max_forward_err"] == 1.0
    assert result["max_backward_err"] == 2.0
    assert result["forward_cases"] == 20 and result["backward_cases"] == 6
    assert result["perf_ms_16k_d128"] == 0.5
    assert CONTRACT_KEYS & result.keys(), "结果必须含源码回归判定接受的契约键"


def test_result_rounds_only_aggregate_and_backward():
    result = _load_kernel_test()._result(1.234567891e-06, 9.876543219e-06, 0.5)
    assert result["max_forward_err"] == 1.234567891e-06, "前向分项保持原值"
    assert result["max_backward_err"] == pytest.approx(9.88e-06), "反向分项按 8 位小数舍入"
    assert result["max_err"] == pytest.approx(9.88e-06)
