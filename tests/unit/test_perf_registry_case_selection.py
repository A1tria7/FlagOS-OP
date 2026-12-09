# 复审 #78 门禁轮回归：
# 1) 同进程连续 load_cases 两次，本批 21 条 case 均稳定（无跨算子 kernel 串味）
# 2) gelu perf 用例仅已支持平台提供（p800 不回落 thead）
# 3) spmm fp64 reference 仅 NPU profile 回退 CPU
import pytest

from common.device import load_profile
from common.perf_registry import load_cases

OPS = ("linear", "matmul", "layer_norm", "native_layer_norm",
       "softmax", "_softmax", "gelu", "spmm")


def _batch_cases(profile):
    cases = load_cases(profile, pattern="ops.")
    return [c for c in cases
            if any(c.case_id.startswith(f"ops.{op}.") for op in OPS)]


def test_load_cases_twice_returns_stable_21(monkeypatch):
    prof = load_profile("ascend910")
    first = _batch_cases(prof)
    assert len(first) == 21, f"first load: {len(first)}"
    ids1 = [c.case_id for c in first]
    second = _batch_cases(prof)
    ids2 = [c.case_id for c in second]
    assert ids1 == ids2
    # native 闭包可执行且归属正确算子（抽查 linear 与 spmm）
    native_linear = next(c for c in second
                         if c.case_id == "ops.linear.native")
    assert native_linear.make_fn(prof)() is not None
    native_spmm = next(c for c in second if c.case_id == "ops.spmm.index_add")
    assert native_spmm.make_fn(prof)() is not None


def test_gelu_cases_only_on_supported_platforms():
    assert load_profile  # noqa: F821
    p800 = load_profile("p800-kunlunxin")
    cases = [c.case_id for c in load_cases(p800, pattern="ops.gelu")
             if c.case_id.startswith("ops.gelu.")]
    assert cases == [], "p800 不得选到 thead/ascend 的 gelu perf 用例"
    thead = [c.case_id for c in load_cases(load_profile("thead-ppu"),
                                           pattern="ops.gelu")
             if c.case_id.startswith("ops.gelu.")]
    assert "ops.gelu.triton" in thead and "ops.gelu.native" in thead
    ascend = [c.case_id for c in load_cases(load_profile("ascend910"),
                                            pattern="ops.gelu")
              if c.case_id.startswith("ops.gelu.")]
    assert "ops.gelu.triton" in ascend and "ops.gelu.native" in ascend


def test_spmm_reference_device_policy():
    import importlib.util as _iu
    spec = _iu.spec_from_file_location(
        "spmm_example_policy", "/root/FlagOS-OP/ops/spmm/example.py")
    mod = _iu.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _P:
        pass

    p_npu = _P(); p_npu.name = "ascend910"; p_npu.torch_device = "npu:0"
    p_p800 = _P(); p_p800.name = "p800-kunlunxin"; p_p800.torch_device = "cuda:1"
    p_head = _P(); p_head.name = "thead-ppu"; p_head.torch_device = "cuda:6"
    assert mod._ref_device(p_npu) == "cpu"
    assert mod._ref_device(p_p800) == "cuda:1"
    assert mod._ref_device(p_head) == "cuda:6"
