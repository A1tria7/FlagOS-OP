# 复审 #78 门禁轮回归（CPU-only，不触设备）：
# 1) 同进程连续 load_cases 两次，本批 21 条 case ID 稳定；并以"替身
#    facade"核对 linear/SpMM 各自选中本算子后端（无跨算子 kernel 串味）
# 2) gelu perf 用例平台白名单：thead/ascend 各选自己后端，p800 为空
# 3) spmm fp64 reference 仅 NPU profile 回退 CPU
import sys

import pytest

from common.device import load_profile
from common.perf_registry import load_cases

OPS = ("linear", "matmul", "layer_norm", "native_layer_norm",
       "softmax", "_softmax", "gelu", "spmm")

_TARGET_IDS = [
    "ops.linear.native", "ops.linear.torch", "ops.linear.reference",
    "ops.matmul.native", "ops.matmul.reference",
    "ops.layer_norm.native", "ops.layer_norm.torch",
    "ops.layer_norm.reference",
    "ops.native_layer_norm.native", "ops.native_layer_norm.torch",
    "ops.native_layer_norm.reference",
    "ops.softmax.native", "ops.softmax.reference",
    "ops._softmax.native", "ops._softmax.reference",
    "ops.gelu.triton", "ops.gelu.native", "ops.gelu.torch",
    "ops.gelu.reference",
    "ops.spmm.index_add", "ops.spmm.reference",
]


class _FakeBackend:
    def __init__(self, tag):
        self.tag = tag


class _FakePlatform:
    """替身 facade：记录 (backend_tag, neutral_name) 选中关系。"""

    def __init__(self, tag):
        self.tag = tag
        self.selected = []

    def get_backend(self, profile_name):
        return _FakeBackend(self.tag)

    def backend_fn(self, backend, name):
        self.selected.append((backend.tag, name))
        return lambda *a, **k: (backend.tag, name)


def _patch_providers(monkeypatch):
    """给 registry 缓存实例注入替身 _load_platform（键=算子 tag）。"""
    import common.perf_registry as R

    orig_load = R._load
    originals = {}
    tags = {op: op for op in OPS}

    def fake_load(pid, path):
        mod = orig_load(pid, path)  # 真实缓存实例（避免递归）
        op = next(op for op in OPS if pid == f"ops.{op}")
        fake = _FakePlatform(tags[op])
        monkeypatch.setattr(mod, "_load_platform", lambda: fake,
                            raising=False)
        originals[pid] = fake
        return mod

    monkeypatch.setattr(R, "_load", fake_load)
    return originals


def test_load_cases_twice_returns_stable_21(monkeypatch):
    prof = load_profile("ascend910")
    first = [c for c in load_cases(prof, pattern="ops.")
             if c.case_id in _TARGET_IDS]
    assert [c.case_id for c in first] == _TARGET_IDS
    second = [c for c in load_cases(prof, pattern="ops.")
              if c.case_id in _TARGET_IDS]
    assert [c.case_id for c in second] == _TARGET_IDS


def test_native_binding_follows_provider(monkeypatch):
    from dataclasses import replace

    prof = load_profile("ascend910")
    fakes = _patch_providers(monkeypatch)
    cases = {c.case_id: c for c in load_cases(prof, pattern="ops.")
             if c.case_id in _TARGET_IDS}
    # 后端归属以 ascend910 profile 完成选择；make_fn 的输入构造改用
    # CPU 配置（替身 fn 不触设备，CPU runner 可复现），归属断言不变
    cpu_inputs = replace(prof, torch_device="cpu")
    fn = cases["ops.linear.native"].make_fn(cpu_inputs)
    assert fn() == ("linear", "linear")
    fn_spmm = cases["ops.spmm.index_add"].make_fn(cpu_inputs)
    assert fn_spmm() == ("spmm", "spmm")
    assert fakes["ops.linear"].selected == [("linear", "linear")]
    assert fakes["ops.spmm"].selected == [("spmm", "spmm")]


def test_gelu_platform_selection(monkeypatch):
    # 经替身核对平台选择：thead → triton_level/thead_ppu；ascend →
    # ascend910 backend；p800 → 空列表（不回落 thead）
    import common.perf_registry as R

    calls = []
    orig_load = R._load

    def fake_load(pid, path):
        mod = orig_load(pid, path)
        if pid != "ops.gelu":
            return mod

        def fake_load_by_path(rel, entry):
            calls.append((rel, entry))
            return lambda *a, **k: entry

        def fake_platform():
            class _Backend:
                gelu_triton = lambda *a, **k: "ascend_triton"  # noqa: E731
                gelu_native = lambda *a, **k: "ascend_native"  # noqa: E731

            class _P:
                def get_backend(self, name):
                    calls.append(("ascend_backend", name))
                    return _Backend()

            return _P()

        monkeypatch.setattr(mod, "_load_by_path", fake_load_by_path,
                            raising=False)
        monkeypatch.setattr(mod, "_load_platform", fake_platform,
                            raising=False)
        return mod

    monkeypatch.setattr(R, "_load", fake_load)

    thead = [c.case_id for c in load_cases(load_profile("thead-ppu"),
                                           pattern="ops.gelu.")
             if c.case_id.startswith("ops.gelu.")]
    assert "ops.gelu.triton" in thead and "ops.gelu.native" in thead
    assert ("kernel/triton_level.py", "gelu_triton") in calls
    assert ("kernel/thead_ppu.py", "gelu_ppu") in calls

    calls.clear()
    ascend = [c.case_id for c in load_cases(load_profile("ascend910"),
                                            pattern="ops.gelu.")
              if c.case_id.startswith("ops.gelu.")]
    assert "ops.gelu.triton" in ascend and "ops.gelu.native" in ascend
    assert ("ascend_backend", "ascend910") in calls
    assert not any(rel.startswith("kernel/triton_level")
                   for rel, _ in calls)

    p800 = [c.case_id for c in load_cases(load_profile("p800-kunlunxin"),
                                          pattern="ops.gelu.")
            if c.case_id.startswith("ops.gelu.")]
    assert p800 == [], "p800 不得选到 thead/ascend 的 gelu perf 用例"


def test_efficient_attention_perf_platform_scope():
    # 复审 #81 二轮第 3 点: perf 用例仅 ascend910 入选，
    # CPU/thead/p800 显式排除
    cases = [c.case_id for c in load_cases(load_profile("ascend910"),
                                           pattern="ops.efficient_attention")]
    assert "ops.efficient_attention.a1" in cases
    for name in ("cpu", "thead-ppu", "p800-kunlunxin"):
        cases = [c.case_id for c in load_cases(load_profile(name),
                                               pattern="ops.efficient_attention")]
        assert "ops.efficient_attention.a1" not in cases, (
            f"profile {name} 不得选到 ascend 专属 perf 用例")


def _mk_entry(out_dtype="torch.float16", lse_dtype="torch.float32",
              philox_dtype="torch.int64", mq=64, mk=64,
              out_shape=(2, 64, 4, 32), lse_shape=(2, 4, 64)):
    cases = {}
    for name in ("base_fp16", "base_bf16", "base_fp32", "causal_fp16"):
        # 每用例独立元数据 dict（评审"每次只改一个返回字段, 其余用例
        # 保持原样"的前提——共享 dict 会让单字段改动传染全部用例）
        out_m = {"shape": list(out_shape), "dtype": out_dtype}
        lse_m = {"shape": list(lse_shape), "dtype": lse_dtype}
        phil = {"shape": [], "dtype": philox_dtype}
        cases[name] = {"ok": True, "n_returns": 6,
                       "returns": [out_m, lse_m, phil, dict(phil), mq, mk],
                       "out_dtype": out_dtype, "lse_dtype": lse_dtype,
                       "out_shape": list(out_shape),
                       "lse_shape": list(lse_shape),
                       "max_seqlen": [mq, mk],
                       "out_vs_ref": {"rel": 1e-4},
                       "lse_rel": 1e-7, "lse_rel_all": [1e-7],
                       "out_rel_all": [1e-4]}
    return {"cases": cases, "all_pass": True}


def test_probe_a1_gate_cpu(monkeypatch):
    """复审 #81 四轮: gate 负例由**真实契约校验**计算 ok——
    输出 dtype / LSE dtype / K 长度单项改错均被拒并指明字段。"""
    import importlib.util as _iu
    from pathlib import Path as _P
    _spec = _iu.spec_from_file_location(
        "_probe_mod_for_gate",
        _P(__file__).resolve().parents[2] / "probes"
        / "ascend910_attention_probe.py")
    _m = _iu.module_from_spec(_spec)
    _spec.loader.exec_module(_m)
    _numerical_with_contract = _m._numerical_with_contract

    q_meta = {"shape": [2, 64, 4, 32], "dtype": "torch.float16"}
    k_meta = {"shape": [2, 64, 4, 32], "dtype": "torch.float16"}

    def verdict(entry):
        return _numerical_with_contract(entry, expected_returns=6,
                                        q_meta=q_meta, k_meta=k_meta)

    # 正例: ok 由校验计算为 True
    r = _mk_entry()
    v = verdict(r["cases"]["base_fp16"])
    assert v["numerical_pass"] and not v["contract_errors"]

    # 负例 1: output dtype fp32（与输入 fp16 不符）
    r = _mk_entry(out_dtype="torch.float32")
    v = verdict(r["cases"]["base_fp16"])
    assert not v["numerical_pass"]
    assert any("output dtype" in e for e in v["contract_errors"])

    # 负例 2: LSE dtype fp64
    r = _mk_entry(lse_dtype="torch.float64")
    v = verdict(r["cases"]["base_fp16"])
    assert not v["numerical_pass"]
    assert any("lse dtype" in e for e in v["contract_errors"])

    # 负例 3: K 长度 1（与实际 Sk=64 不符）
    r = _mk_entry(mk=1)
    v = verdict(r["cases"]["base_fp16"])
    assert not v["numerical_pass"]
    assert any("max_seqlen_batch_k expected 64, got 1" in e
               for e in v["contract_errors"])

    # 负例 4/5（复审 #81 五轮）: rel 为 NaN 必须拒绝（`v > limit` 放过 NaN；
    # NaN 前向的误差归约同为 NaN）——每次只改一个实际误差值
    for field, key in (("output", "out_rel_all"), ("lse", "lse_rel_all")):
        e = _mk_entry()["cases"]["base_fp16"]
        e[key] = [float("nan")]
        v = verdict(e)
        assert not v["numerical_pass"], f"NaN {field} 被放过"
        assert any(field in x and "finite" in x
                   for x in v["contract_errors"]), v["contract_errors"]

    # gate 用同一判定
    gate_a1_registered = _m.gate_a1_registered
    for mutate, field in (
            # 只改"原始返回值"侧: returns 元数据 + 对外 dtype 字段
            # （等价于 raw[0].to(fp32) / raw[1].to(fp64) / raw[5]=1）
            (lambda e: (e["returns"][0].update({"dtype": "torch.float32"}),
                        e.update({"out_dtype": "torch.float32"})),
             "output dtype"),
            (lambda e: (e["returns"][1].update({"dtype": "torch.float64"}),
                        e.update({"lse_dtype": "torch.float64"})),
             "lse dtype"),
            (lambda e: (e["returns"].__setitem__(5, 1),
                        e.update({"max_seqlen": [64, 1]})),
             "max_seqlen_batch_k")):
        probe = _mk_entry()
        # 仅改错 base_fp16 一项的"原始返回值"；其余用例保持原样
        # （与复审回放表一致: 输出/校验全由真实契约逻辑计算）
        mutate(probe["cases"]["base_fp16"])
        c = probe["cases"]["base_fp16"]
        c["ok"] = verdict(c)["numerical_pass"]
        c["contract_errors"] = verdict(c)["contract_errors"]
        rc, bad = gate_a1_registered(probe)
        assert rc == 1 and bad == ["base_fp16"], (rc, bad)
        # 归档 JSON 中的错误字段诊断（评审要求"定位到用例和错误字段"）
        diag = json.dumps(probe["cases"]["base_fp16"])
        assert field in diag, (field, diag)


import json  # noqa: E402


def test_spmm_reference_device_policy():
    from ops.spmm.example import _ref_device

    class _P:
        pass

    p_npu = _P(); p_npu.name = "ascend910"; p_npu.torch_device = "npu:0"
    p_p800 = _P(); p_p800.name = "p800-kunlunxin"; p_p800.torch_device = "cuda:1"
    p_head = _P(); p_head.name = "thead-ppu"; p_head.torch_device = "cuda:6"
    assert _ref_device(p_npu) == "cpu"
    assert _ref_device(p_p800) == "cuda:1"
    assert _ref_device(p_head) == "cuda:6"
