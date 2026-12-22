# 复审 #83 二轮回归（CPU，调用两个脚本的真实 main()）：
# 1) check_accuracy: 数学替身 + K/V 梯度 hook 注入 NaN——dk/dv 任一 NaN
#    时 main() 退出码 1 且诊断含样本与字段；失败判定分支被禁用时本测试
#    会因真实退出码变红
# 2) bench_perf: 替换设备调用让实现按用例成功/抛错——必测项（a1/
#    flaggems4）失败 → rc=1；仅 native 已知 NotImplementedError → rc=0；
#    native 其他 RuntimeError → rc=1
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
CA_PATH = ROOT / "ops" / "efficient_attention" / "script" / "check_accuracy.py"
BP_PATH = ROOT / "ops" / "efficient_attention" / "script" / "bench_perf.py"
GOLDEN = ROOT / "ops" / "efficient_attention" / "goldendata" / "data"


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _NpuStub:
    device_count = staticmethod(lambda: 1)
    get_device_count = staticmethod(lambda: 1)
    set_device = staticmethod(lambda dev: None)
    get_device_name = staticmethod(lambda dev: "cpu-stub")
    synchronize = staticmethod(lambda dev=None: None)
    is_available = staticmethod(lambda: False)


def test_check_accuracy_main_detects_grad_nan(monkeypatch, tmp_path, capsys):
    mod = _load_mod("ca_main_real", CA_PATH)
    monkeypatch.setattr(torch, "npu", _NpuStub, raising=False)
    monkeypatch.setattr(sys, "argv", ["check_accuracy.py", "--device", "cpu"])

    # 单样本黄金：数值由替身数学的 **double 域** 生成（判卷自洽，不依赖
    # reference.py 数值）；index 只含一条
    first = sorted(GOLDEN.glob("*.pt"))[0]
    real = torch.load(first, weights_only=False)
    q0, k0, v0 = real["q"], real["k"], real["v"]
    causal0 = bool(real["causal"])
    causal0 = False   # 本替身不含 causal 掩码, 取非 causal 样本口径

    def _double_ref(q, k, v):
        qd = q.float().double().transpose(1, 2).requires_grad_(True)
        kd = k.float().double().transpose(1, 2).requires_grad_(True)
        vd = v.float().double().transpose(1, 2).requires_grad_(True)
        s = torch.einsum("bhid,bhjd->bhij", qd, kd) * (qd.shape[-1] ** -0.5)
        lse = torch.logsumexp(s, -1)
        pp = torch.softmax(s, -1)
        out = torch.einsum("bhij,bhjd->bhid", pp, vd)
        dq, dk, dv = torch.autograd.grad(out, (qd, kd, vd),
                                         torch.ones_like(out))
        return (out.transpose(1, 2), lse,
                dq.transpose(1, 2), dk.transpose(1, 2), dv.transpose(1, 2))

    out0, lse0, dq0, dk0, dv0 = _double_ref(q0, k0, v0)
    data_dir = tmp_path / "goldendata" / "data"
    data_dir.mkdir(parents=True)
    # torch.load 被 monkeypatch：文件存在性足够（返回下方 stub payload）
    (data_dir / "index.json").write_text(json.dumps({
        "op": "efficient_attention", "device": "cpu", "files": [
            {"file": first.name, "dtype": "float32",
             "causal": causal0, "special": None}]}))
    monkeypatch.setattr(mod, "HERE", tmp_path, raising=False)
    monkeypatch.setattr(torch, "load",
                        lambda *a, **k: dict(real), raising=False)

    state = {"field": "none"}

    def fake_eaf(q, k, v, bias, cq, ck, mq, mk, p, cmt, cls, **kw):
        class _F(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x

            @staticmethod
            def backward(ctx, g):
                return (torch.full_like(g, float("nan")),)

        # 主图: NaN 注入挂在 main 的可微叶上（一次执行, 复审 #81 四轮
        # "second time" 教训——替身内不再嵌套 autograd.grad）
        with torch.enable_grad():
            # 入参 BSHD → BHSD 域计算（与实现/黄金契约一致）→ 返回转回
            qd = q.float().double().transpose(1, 2)
            kd = k.float().double().transpose(1, 2)
            vd = v.float().double().transpose(1, 2)
            if state["field"] == "dv":
                vd = _F.apply(vd)
            elif state["field"] == "dk":
                kd = _F.apply(kd)
            s = torch.einsum("bhid,bhjd->bhij", qd, kd) \
                * (qd.shape[-1] ** -0.5)
            pp = torch.softmax(s, -1)
            out = torch.einsum("bhij,bhjd->bhid", pp, vd)
        return (out.transpose(1, 2).to(q.dtype),
                lse0.to(q.device).float(),
                None, None, 64, 64)

    import kernel.ascend910 as km
    monkeypatch.setattr(km, "efficient_attention_forward", fake_eaf,
                        raising=False)

    import kernel.ascend910 as km
    monkeypatch.setattr(km, "efficient_attention_forward", fake_eaf,
                        raising=False)

    rc = mod.main()
    assert rc == 0, "原样替身应全部 PASS"
    out_text = capsys.readouterr().out
    assert "1/1 PASS" in out_text

    state["field"] = "dk"
    assert mod.main() == 1, "dk 全 NaN 必须非零退出"
    out_text = capsys.readouterr().out
    assert "dk_rel=nan" in out_text and first.name in out_text

    state["field"] = "dv"
    assert mod.main() == 1, "dv 全 NaN 必须非零退出"
    out_text = capsys.readouterr().out
    assert "dv_rel=nan" in out_text


def test_bench_perf_main_exit_codes(monkeypatch, capsys):
    mod = _load_mod("bp_main_real", BP_PATH)
    monkeypatch.setattr(torch, "npu", _NpuStub, raising=False)
    monkeypatch.setattr(sys, "argv", ["bench_perf.py", "--device", "cpu"])

    def a1_ok(q, k, v, bias, cq, ck, mq, mk, p, cmt, cls, **kw):
        return q.float().mean() * 0 + q.float().sum()

    def f4_ok(qb, kb, vb, bias, cls, p, causal):
        print("[f4_ok called]")
        return (torch.zeros(()), torch.zeros(()), None, None)

    def native_ok(q, k, v):
        raise NotImplementedError("Could not run 'aten::_efficient_"
                                  "attention_forward' with arguments "
                                  "from the 'CPU' backend")

    def native_other(q, k, v):
        raise RuntimeError("some other failure")

    def a1_fail(q, k, v, bias, cq, ck, mq, mk, p, cmt, cls, **kw):
        raise RuntimeError("injected A1 failure")

    def f4_fail(qb, kb, vb, bias, cls, p, causal):
        raise RuntimeError("injected FlagGems failure")

    def _patch(a1, f4, native):
        # bench main 内 _load 会 exec 真模块文件（重置属性）——
        # 替换 bp._load 返回带成功替身的 stub 模块
        stub_mod = importlib.util.module_from_spec(
            importlib.util.spec_from_file_location(
                "effattn_kernel", BP_PATH))
        stub_mod.efficient_attention_forward = a1
        monkeypatch.setattr(mod, "_load", lambda name, path: stub_mod,
                            raising=False)
        # stub 整个 FlagGems 子模块对象（from-import 从 sys.modules 取
        # 模块后取属性——真 libentry 函数内部触 torch.npu.device 等，
        # patch 属性无法阻止其执行，复审 #83 二轮实证）
        f4_stub_mod = importlib.util.module_from_spec(
            importlib.util.spec_from_file_location(
                "flag_gems.ops._scaled_dot_product_efficient_attention",
                BP_PATH))
        f4_stub_mod._scaled_dot_product_efficient_attention = f4
        monkeypatch.setitem(sys.modules,
                            "flag_gems.ops._scaled_dot_product_"
                            "efficient_attention", f4_stub_mod)
        monkeypatch.setattr(mod, "_native_eff", native, raising=False)

    # 场景 A: 两必测成功 + native 已知 NotImplementedError → rc=0
    _patch(a1_ok, f4_ok, native_ok)
    rc = mod.main()
    assert rc == 0, "仅 native 已知缺口时应 rc=0"
    capsys.readouterr()

    # 场景 B: 仅 A1 失败 → rc=1
    _patch(a1_fail, f4_ok, native_ok)
    rc = mod.main()
    assert rc == 1, "A1 失败必须 rc=1"
    out_text = capsys.readouterr().out
    assert "A1" in out_text and "injected A1 failure" in out_text

    # 场景 C: 仅 FlagGems 失败 → rc=1
    _patch(a1_ok, f4_fail, native_ok)
    rc = mod.main()
    assert rc == 1, "FlagGems 失败必须 rc=1"

    # 场景 D: 两必测成功 + native 其他 RuntimeError → rc=1
    _patch(a1_ok, f4_ok, native_other)
    rc = mod.main()
    assert rc == 1, "native 非 NotImplementedError 也必须 rc=1"
    out_text = capsys.readouterr().out
    assert "some other failure" in out_text
