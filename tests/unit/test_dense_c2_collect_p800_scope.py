# dense_c2_collect 的 P800 范围/命名回归（审阅 2026-12-03 第 2 点）。
#
# 曾回归: 采集器的输出文件名/平台字段硬编码 thead-ppu-c2——传入 P800
# profile 时会写出 7 份 e2e_vllm_c2_thead-ppu-c2.json（内容标 thead,
# 且含 #35 跟踪的 matmul）, 默认输出目录下会覆盖仓库现有平头哥报告。
# 修复后: profile/平台/文件名/算子范围从实际 profile 派生。
#
# 本回归（CPU, mock 引擎双跑）:
#   - P800 采集只写**六份** `e2e_vllm_c2_p800-kunlunxin-gems5.json`
#    （不含 matmul——#35 范围）, payload 平台字段 = p800-kunlunxin;
#   - 已存在的平头哥命名报告内容**逐字节不变**（不被覆盖）。
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import dense_c2_collect as coll  # noqa: E402

P800 = "p800-kunlunxin-gems5"
SIX_OPS = {"linear", "layer_norm", "native_layer_norm",
           "softmax", "_softmax", "gelu"}


def _canned_run(match: bool = True) -> dict:
    tokens = {"baseline": [[1, 2, 3]], "injected": [[1, 2, 3]]}
    return {
        "output_match": match,
        "counts": {"linear": 3},
        "baseline_counts": {},
        "baseline_zero_injection": True,
        "hit_records": [{"op": op, "pid": 4242,
                         "hit_times": [11.0, 12.0]}
                        for op in ("linear", "layer_norm",
                                   "native_layer_norm", "softmax",
                                   "_softmax", "gelu")],
        "generate_window": [10.0, 20.0],
        "runner_pid": None,
        "tokens": tokens,
        "latency_s": {"base": 1.0, "inj": 1.1},
        "probe": {},
    }


@pytest.fixture
def collector_env(tmp_path, monkeypatch, request):
    # mock_run_model=False: run_model 真实执行（环境捕获回归需让 env
    # 设置生效, 只 mock harness 边界的 run_real_vllm）
    mock_run_model = getattr(request, "param", True)
    """临时 out-root + 预置平头哥命名报告（哨兵内容）+ mock 引擎双跑。"""
    out_root = tmp_path / "out"
    thead_dir = out_root / "linear" / "reports"
    thead_dir.mkdir(parents=True)
    sentinel = '{"sentinel": "thead-ppu-c2 report — must not be touched"}'
    (thead_dir / "e2e_vllm_c2_thead-ppu-c2.json").write_text(sentinel)
    for d in ("llama", "gpt2"):
        (tmp_path / f"flagos_tiny_{d}").mkdir()
        (tmp_path / f"flagos_tiny_{d}" / "config.json").write_text("{}")
    if mock_run_model:
        monkeypatch.setattr(coll, "run_model", lambda *a, **k: _canned_run())
    monkeypatch.setenv("C2_FLAGOS_DEVICE", P800)
    monkeypatch.setenv("C2_A1_PLATFORM", "p800-kunlunxin")
    monkeypatch.setenv("C2_A1_PROBE_DEVICE", "cuda:0")
    monkeypatch.setenv("GELU_P800_IMPL", "triton")
    monkeypatch.setattr(sys, "argv", [
        "prog", "--device", "cuda:0",
        "--out-root", str(out_root),
        "--llama", str(tmp_path / "flagos_tiny_llama"),
        "--gpt2", str(tmp_path / "flagos_tiny_gpt2"),
    ])
    return out_root, sentinel


def test_p800_collect_writes_six_reports_and_preserves_thead(
        collector_env, capsys):
    out_root, sentinel = collector_env
    rc = coll.main()
    assert rc in (0, 1), f"采集器异常退出: {rc}"
    # 恰好六份 P800 报告（#64 六入口, 无 matmul）
    p800_files = sorted(
        out_root.glob("*/reports/e2e_vllm_c2_p800-kunlunxin-gems5.json"))
    assert {f.parent.parent.name for f in p800_files} == SIX_OPS
    # payload 平台字段派生
    payload = json.loads(p800_files[0].read_text())
    assert payload["profile"] == P800
    assert payload["platform"] == "p800-kunlunxin"
    assert "matmul" not in {json.loads(f.read_text())["op"] for f in p800_files}
    # 已有平头哥命名报告逐字节不变
    assert (out_root / "linear" / "reports" / "e2e_vllm_c2_thead-ppu-c2.json"
            ).read_text() == sentinel


@pytest.mark.parametrize("collector_env", [False], indirect=True)
def test_p800_launch_env_matches_report(collector_env, monkeypatch):
    """环境捕获回归（审阅 2026-12-03 补充）: 断言 P800 启动时的执行参数
    与报告一致——FLAGOS_A1_OPS=六入口、A1_PLATFORM、无 matmul 探针、
    GELU_P800_IMPL=triton。防止执行参数与报告再次分离。

    与 scope 测试的差异: 不 mock run_model 本身（真实执行, 让 env 设置
    生效）, 只 mock harness 边界的 run_real_vllm 并捕获当时的环境。
    """
    out_root, sentinel = collector_env
    import os
    import _aten_harness as H

    captured = {}

    def fake_run_real_vllm(profile):
        captured.update({
            "FLAGOS_DEVICE": os.environ.get("FLAGOS_DEVICE"),
            "FLAGOS_A1_OPS": os.environ.get("FLAGOS_A1_OPS"),
            "A1_PLATFORM": os.environ.get("A1_PLATFORM"),
            "A1_ENGINE_PROBE_OPS": os.environ.get("A1_ENGINE_PROBE_OPS"),
            "GELU_P800_IMPL": os.environ.get("GELU_P800_IMPL"),
        })
        return _canned_run()

    monkeypatch.setattr(H, "run_real_vllm", fake_run_real_vllm)
    coll.main()
    assert captured["FLAGOS_DEVICE"] == P800
    # 执行层注册范围 = 报告范围（#64 六入口, 无 matmul）
    assert captured["FLAGOS_A1_OPS"] == (
        "linear,layer_norm,native_layer_norm,softmax,_softmax,gelu")
    assert captured["A1_PLATFORM"] == "p800-kunlunxin"
    # matmul 探针为 thead/#35 范围: P800 不设置
    assert captured["A1_ENGINE_PROBE_OPS"] is None
    # GELU 路由启动前确定并写入报告（payload gelu_impl 同源）
    assert captured["GELU_P800_IMPL"] == "triton"
    payload = json.loads(
        (out_root / "gelu" / "reports"
         / "e2e_vllm_c2_p800-kunlunxin-gems5.json").read_text())
    assert payload.get("gelu_impl") == "triton"


@pytest.mark.parametrize("collector_env", [False], indirect=True)
def test_p800_profile_only_execution_matches_report(collector_env, monkeypatch):
    """仅设 C2_FLAGOS_DEVICE（不设 C2_A1_PLATFORM）→ 执行与报告同平台
    （审阅 2026-12-05 第 2 点: 此前两处 fallback 不一致而分叉）。"""
    out_root, sentinel = collector_env
    import os
    import _aten_harness as H

    captured = {}

    def fake_run_real_vllm(profile):
        captured["A1_PLATFORM"] = os.environ.get("A1_PLATFORM")
        captured["FLAGOS_A1_OPS"] = os.environ.get("FLAGOS_A1_OPS")
        return _canned_run()

    monkeypatch.setattr(H, "run_real_vllm", fake_run_real_vllm)
    monkeypatch.delenv("C2_A1_PLATFORM", raising=False)
    coll.main()
    # 执行层平台 = 报告平台 = p800-kunlunxin（单次解析同源）
    assert captured["A1_PLATFORM"] == "p800-kunlunxin"
    assert captured["FLAGOS_A1_OPS"] == (
        "linear,layer_norm,native_layer_norm,softmax,_softmax,gelu")
    payload = json.loads(
        (out_root / "linear" / "reports"
         / "e2e_vllm_c2_p800-kunlunxin-gems5.json").read_text())
    assert payload["platform"] == "p800-kunlunxin"


@pytest.mark.parametrize("collector_env", [False], indirect=True)
def test_p800_baseline_contamination_fails_verdict(collector_env, monkeypatch,
                                                   tmp_path):
    """污染基线回放（审阅 2026-12-10 第 1 点）: 同一组输入分别回放干净
    与污染基线——污染侧 verdict=FAIL 并点名模型与计数, 命令退出非零;
    干净侧 PASS。两份报告各携带基线实测值。"""
    out_root, sentinel = collector_env
    import os
    import _aten_harness as H

    state = {"contaminated": False}

    def fake_run_real_vllm(profile):
        run = _canned_run()
        if state["contaminated"]:
            run["baseline_counts"] = {"linear": 3}
            run["baseline_zero_injection"] = False
        return run

    monkeypatch.setattr(H, "run_real_vllm", fake_run_real_vllm)
    monkeypatch.setattr(sys, "argv", [
        "prog", "--device", "cuda:0", "--out-root", str(out_root),
        # 预置 config.json 的 fake 模型目录（避免 CI 无 tokenizers 时
        # 触发 build_tiny_gpt2 子进程——环境性失败, 非本回归目标）
        "--llama", str(tmp_path / "flagos_tiny_llama"),
        "--gpt2", str(tmp_path / "flagos_tiny_gpt2"),
    ])
    # 干净基线
    rc_clean = coll.main()
    clean_payload = json.loads(
        (out_root / "linear" / "reports"
         / "e2e_vllm_c2_p800-kunlunxin-gems5.json").read_text())
    clean_copy = json.dumps(clean_payload)
    # 污染基线（同组输入, 基线命中 {"linear":3}）
    state["contaminated"] = True
    rc_dirty = coll.main()
    dirty_payload = json.loads(
        (out_root / "linear" / "reports"
         / "e2e_vllm_c2_p800-kunlunxin-gems5.json").read_text())
    assert rc_clean == 0
    assert rc_dirty == 1, "污染基线必须使命令退出非零"
    assert clean_payload["verdict"]["status"] == "PASS"
    assert dirty_payload["verdict"]["status"] == "FAIL"
    fails = " ".join(dirty_payload["verdict"]["failures"])
    assert "tiny-llama" in fails and "'linear': 3" in fails, fails
    # 两份报告各自保留基线实测值
    for model in ("tiny-llama", "tiny-gpt2"):
        assert clean_payload["models"][model]["baseline_counts"] == {}
        assert clean_payload["models"][model]["baseline_zero_injection"] is True
        assert dirty_payload["models"][model]["baseline_counts"] == {
            "linear": 3}
        assert dirty_payload["models"][model][
            "baseline_zero_injection"] is False
