from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import pytest
import re
import torch


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "ops" / "gelu" / "script" / "bench_perf.py"
SPEC = importlib.util.spec_from_file_location("gelu_bench_perf", SCRIPT)
BENCH = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(BENCH)


def test_pr77_suite_keeps_migrated_boundary_shapes():
    assert BENCH._suite_cases("pr77") == (
        ("tail_hidden", (1, 14336)),
        ("small_activation", (64, 1024)),
        ("transformer", (2, 64, 4096)),
        ("throughput", (2048, 2048)),
    )
    merged = BENCH._suite_cases("merged")
    assert len(merged) == len(BENCH.CORE_CASES) + len(BENCH.PR77_CASES)
    assert len({shape for _, shape in merged}) == len(merged)


def test_csv_contract_rejects_unknown_empty_and_duplicate_values():
    assert BENCH._parse_csv("none,tanh", BENCH.MODES, "modes") == [
        "none", "tanh"]
    with pytest.raises(ValueError, match="must not be empty"):
        BENCH._parse_csv("", BENCH.MODES, "modes")
    with pytest.raises(ValueError, match="unsupported"):
        BENCH._parse_csv("bad", BENCH.MODES, "modes")
    with pytest.raises(ValueError, match="duplicate"):
        BENCH._parse_csv("tanh,tanh", BENCH.MODES, "modes")


def test_child_command_carries_complete_case_identity():
    args = argparse.Namespace(
        profile="p800-kunlunxin", device="cuda:0", warmup=20,
        iters=100, seed=7)
    cmd = BENCH._child_command(
        args, "transformer", (2, 64, 4096), "float16", "tanh", "triton")
    assert "--child" in cmd
    for value in (
            "p800-kunlunxin", "cuda:0", "transformer", "2,64,4096",
            "float16", "tanh", "triton", "20", "100", "7"):
        assert value in cmd


def test_extract_record_requires_exactly_one_sentinel_object():
    payload = {"case": "transformer", "latency_ms": 0.1}
    stdout = "noise\n" + BENCH.SENTINEL + json.dumps(payload) + "\n"
    assert BENCH._extract_record(stdout) == payload
    with pytest.raises(ValueError, match="expected one"):
        BENCH._extract_record("noise only")
    with pytest.raises(ValueError, match="expected one"):
        BENCH._extract_record(stdout + BENCH.SENTINEL + "{}\n")


# ── #84 复审正反例（经实际汇总入口 _run_isolated 回放） ──────────────
# 维护者复审两项:
#   1. 父进程不得接受空结果/错身份/非有限耗时——汇总时逐例校验身份与
#      latency（有限正数）, 违例保留出错用例并使命令非零退出;
#   2. 请求 Triton 但实际零命中（fallback 被计时）→ 判该项未通过。
# 本组测试只替换子进程边界（subprocess.run）, 父进程聚合/校验/失败
# 记账按真实路径执行。

_NS = argparse.Namespace(
    profile="p800-kunlunxin", device="cuda:0", suite="core",
    modes="none", impls="triton", warmup=1, iters=1, seed=1,
    case_timeout=5)


class _FakeProc:
    def __init__(self, stdout, rc=0):
        self.stdout = stdout
        self.stderr = ""
        self.returncode = rc


def _record_from_cmd(cmd):
    """按真实子进程命令行解析 case 身份, 构造一份合格记录。"""
    def pick(flag):
        return cmd[cmd.index(flag) + 1]
    return {
        "impl": pick("--impl"),
        "shape": [int(v) for v in pick("--shape").split(",")],
        "numel": 1,
        "dtype": pick("--dtype"),
        "approximate": pick("--approximate"),
        "latency_ms": 0.5,
        "GBps": 1.0,
        "warmup": int(pick("--warmup")),
        "iters": int(pick("--iters")),
        "seed": int(pick("--seed")),
        "case": pick("--case-name"),
        "profile": "p800-kunlunxin",
        "device": pick("--device"),
        "device_name": "fake",
        "triton_fwd_hits": 8,
        "measured_impl": "triton",
        "fallback_reason": None,
    }


def _patch_child(monkeypatch, mutate=None, rc=0, raw_payload=None):
    """替换子进程边界（父进程聚合/校验路径保持真实）。

    mutate: 对按命令行身份生成的合格记录做变换（构造错身份/NaN/零命中等
    反例）; raw_payload: 直接返回固定对象（空对象用例）。"""
    def fake_run(cmd, capture_output=True, text=True, timeout=None,
                 env=None, check=False):
        payload = (raw_payload if raw_payload is not None
                   else _record_from_cmd(cmd))
        if mutate is not None:
            mutate(payload)
        return _FakeProc(BENCH.SENTINEL + json.dumps(payload, allow_nan=True),
                         rc)
    monkeypatch.setattr(BENCH.subprocess, "run", fake_run, raising=True)
    # 父进程平台解析改走共用加载器替身（canonical 名固定, 不触真栈）
    monkeypatch.setattr(BENCH, "_load_profile",
                        lambda name=None: type(
                            "P", (), {"name": "p800-kunlunxin"})(),
                        raising=True)


def test_run_isolated_accepts_valid_record(monkeypatch):
    _patch_child(monkeypatch)
    records, failures = BENCH._run_isolated(_NS)
    assert failures == 0
    assert all("error" not in r for r in records)
    assert all(r.get("measured_impl") == "triton" for r in records)


def test_run_isolated_rejects_empty_object(monkeypatch):
    _patch_child(monkeypatch, raw_payload={})
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    assert all("缺字段" in r["error"] for r in records)


def test_run_isolated_rejects_wrong_identity(monkeypatch):
    def wrong_identity(record):
        record["case"] = "not_the_planned_case"
        record["impl"] = "native"
    _patch_child(monkeypatch, mutate=wrong_identity)
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    assert all(("身份不符" in r["error"]) or ("impl 不符" in r["error"])
               for r in records)


def test_run_isolated_rejects_nan_latency(monkeypatch):
    _patch_child(monkeypatch, mutate=lambda r: r.update(
        latency_ms=float("nan")))
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    assert all("latency_ms" in r["error"] for r in records)


def test_run_isolated_rejects_zero_triton_hits(monkeypatch):
    """请求 triton 但零命中: 判未通过, error 携带回退原因, 子进程实测
    数据保留在 measured 字段（不计入有效测量）。"""
    _patch_child(monkeypatch, mutate=lambda r: r.update(
        triton_fwd_hits=0, measured_impl="fallback",
        fallback_reason="erf 不可用（triton 依赖缺失）"))
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    # 新校验口径（#68 复审第 3 点）: 零命中由「正整数实际命中」拦截,
    # error 携带 measured_impl 与 fallback_reason
    assert all("正整数实际命中" in r["error"] for r in records)
    assert all("measured_impl='fallback'" in r["error"] for r in records)
    assert all(r["measured"]["fallback_reason"] ==
               "erf 不可用（triton 依赖缺失）" for r in records)
    assert all(r["error"] != r["measured"].get("latency_ms")
               for r in records)


def test_run_isolated_child_rc_nonzero_still_fails(monkeypatch):
    _patch_child(monkeypatch, rc=3)
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    assert all("child rc=3" in r["error"] for r in records)


# ── #68 复审第 1 点: 直接执行 _child_record（真实子进程路径） ────────
# 曾回归: 命中取证段引用未定义的 record → 真实子进程 NameError（此前
# 测试只替换子进程边界, 未捕获）。本组直接执行 _child_record, 覆盖
# native / Triton 正命中 / 零命中 / 无探针四条路径。
import sys
import types


class _FakeBackend:
    """gelu 平台后端替身（gelu 调用即计入 hits, 可模拟零命中回退）。"""

    def __init__(self, with_probe=True, gelu_increments=True):
        self.erf = None            # 触发「erf 不可用」回退原因
        self.with_probe = with_probe
        self.gelu_increments = gelu_increments
        self._fwd_calls = 0

    def gelu(self, x, approximate="none"):
        if self.gelu_increments:
            self._fwd_calls += 1
        return torch.zeros_like(x)

    def triton_hits(self):
        return {"fwd": self._fwd_calls, "bwd": 0}

    def _has_kunlunxin_stack(self):
        return False

    def _device_is_p800(self, device):
        return False

    def _eligible(self, t):
        return False


def _install_fake_stack(monkeypatch, backend):
    """直接执行 _child_record 的替身: 共用加载器 → 假平台/假 facade。"""
    monkeypatch.setattr(BENCH, "_load_profile",
                        lambda name=None: type(
                            "P", (), {"name": "p800-kunlunxin"})(),
                        raising=True)
    monkeypatch.setattr(BENCH, "_load_facade",
                        lambda: types.SimpleNamespace(
                            get_backend=lambda name: backend),
                        raising=True)
    monkeypatch.setattr(BENCH.torch.cuda, "set_device",
                        lambda *a, **k: None, raising=True)


def _child_args(impl):
    return argparse.Namespace(
        profile="p800-kunlunxin", shape="4", dtype="float16",
        approximate="tanh", impl=impl, seed=1, warmup=1, iters=1,
        device="cpu", case_name="case")


def test_child_record_direct_native_path(monkeypatch):
    backend = _FakeBackend()
    _install_fake_stack(monkeypatch, backend)
    rec = BENCH._child_record(_child_args("native"))
    assert rec["measured_impl"] == "native"          # 请求值即实测值
    assert rec["triton_fwd_hits"] is None            # 无探针参与
    assert rec["fallback_reason"] is None


def test_child_record_direct_triton_positive_hits(monkeypatch):
    backend = _FakeBackend(gelu_increments=True)
    _install_fake_stack(monkeypatch, backend)
    rec = BENCH._child_record(_child_args("triton"))
    # 命中差值 = warmup + iters 次真实调用（1+1=2）
    assert rec["triton_fwd_hits"] == 2
    assert rec["measured_impl"] == "triton"
    assert rec["fallback_reason"] is None


def test_child_record_direct_triton_zero_hits(monkeypatch):
    backend = _FakeBackend(gelu_increments=False)    # 模拟内部回退
    _install_fake_stack(monkeypatch, backend)
    rec = BENCH._child_record(_child_args("triton"))
    assert rec["triton_fwd_hits"] == 0
    assert rec["measured_impl"] == "fallback"
    assert "erf 不可用" in rec["fallback_reason"]


def test_child_record_direct_no_probe_backend(monkeypatch):
    class _NoProbe(_FakeBackend):
        # 无探针后端: 属性存在但访问即 AttributeError → hasattr False
        @property
        def triton_hits(self):
            raise AttributeError("no probe backend")

    backend = _NoProbe()
    _install_fake_stack(monkeypatch, backend)
    rec = BENCH._child_record(_child_args("triton"))
    assert rec["triton_fwd_hits"] is None             # 无探针 → None
    assert rec["measured_impl"] == "triton"           # 请求值
    assert rec["fallback_reason"] is None


# ── #68 复审第 3 点: P800+triton 命中校验反例（父进程汇总路径） ──────
def test_run_isolated_rejects_missing_hits_field(monkeypatch):
    _patch_child(monkeypatch, mutate=lambda r: r.pop("triton_fwd_hits"))
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    assert all("正整数实际命中" in r["error"] for r in records)


def test_run_isolated_rejects_negative_hits(monkeypatch):
    _patch_child(monkeypatch, mutate=lambda r: r.update(triton_fwd_hits=-1,
                                                        measured_impl="fallback",
                                                        fallback_reason="x"))
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    assert all("正整数实际命中" in r["error"] for r in records)


def test_run_isolated_rejects_null_hits(monkeypatch):
    _patch_child(monkeypatch, mutate=lambda r: r.update(triton_fwd_hits=None,
                                                        measured_impl="triton"))
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    assert all("正整数实际命中" in r["error"] for r in records)


def test_run_isolated_rejects_positive_hits_but_fallback(monkeypatch):
    _patch_child(monkeypatch, mutate=lambda r: r.update(
        triton_fwd_hits=5, measured_impl="fallback",
        fallback_reason="路由条件未满足"))
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    assert all("实测 impl 与请求不符" in r["error"] for r in records)


def test_run_isolated_accepts_bool_hits_rejected(monkeypatch):
    """布尔命中值（True）不得当作正整数（isinstance(bool, int) 陷阱）。"""
    _patch_child(monkeypatch, mutate=lambda r: r.update(triton_fwd_hits=True,
                                                        measured_impl="triton"))
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    assert all("正整数实际命中" in r["error"] for r in records)


# ── #68 复审 P1: 命令行入口（曾回归: 集成时丢失文件尾 11 行——无
# json 写盘/退出码/main() 调用, --help 无输出且全部退出 0） ──────────

def test_cli_help_prints_usage_and_exits_zero():
    """真实脚本入口: --help 有帮助文本且退出 0。"""
    import subprocess
    proc = subprocess.run([sys.executable, str(SCRIPT), "--help"],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0
    assert "usage" in proc.stdout.lower()


def test_cli_iters_zero_exits_nonzero():
    import subprocess
    proc = subprocess.run([sys.executable, str(SCRIPT), "--iters", "0"],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0
    assert "iters" in (proc.stderr + proc.stdout)


def test_cli_main_writes_json_and_exit_zero(monkeypatch, tmp_path):
    """走真实 main(): 成功路径写出 JSON（profile=实际解析平台）且退出 0。"""
    _patch_child(monkeypatch)                      # 假子进程（合格记录）
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", [
        "prog", "--device", "cpu", "--profile", "p800-kunlunxin",
        "--suite", "core", "--modes", "none", "--impls", "native",
        "--warmup", "1", "--iters", "1",
        "--json-out", str(out)])
    rc = BENCH.main()
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["failures"] == 0
    assert payload["profile"] == "p800-kunlunxin"   # 自动解析平台非空
    assert all("error" not in r for r in payload["records"])
    assert payload["isolated_subprocess_per_case"] is True


def test_cli_main_failure_keeps_reason_and_nonzero_exit(monkeypatch, tmp_path):
    _patch_child(monkeypatch, mutate=lambda r: r.update(
        case="not_the_planned_case"))
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", [
        "prog", "--device", "cpu", "--profile", "p800-kunlunxin",
        "--suite", "core", "--modes", "none", "--impls", "native",
        "--warmup", "1", "--iters", "1",
        "--json-out", str(out)])
    rc = BENCH.main()
    assert rc == 1                                  # 失败 → 非零退出
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["failures"] == len(payload["records"]) > 0
    assert all("身份不符" in r["error"] for r in payload["records"])


# ── #68 复审 P2: 平台/设备与父进程请求核对（不以子进程自报为准） ────

def test_run_isolated_rejects_missing_profile_field(monkeypatch):
    _patch_child(monkeypatch, mutate=lambda r: r.pop("profile"))
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    assert all("平台不符" in r["error"] for r in records)


def test_run_isolated_rejects_wrong_platform_report(monkeypatch):
    _patch_child(monkeypatch, mutate=lambda r: r.update(profile="thead-ppu"))
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    assert all("平台不符" in r["error"] for r in records)


def test_run_isolated_rejects_wrong_device_number(monkeypatch):
    _patch_child(monkeypatch, mutate=lambda r: r.update(device="cuda:1"))
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    assert all("设备不符" in r["error"] for r in records)


def test_run_isolated_rejects_unparsable_device(monkeypatch):
    _patch_child(monkeypatch, mutate=lambda r: r.update(device="not-a-device"))
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    assert all("设备字段无法解析" in r["error"] for r in records)


def test_run_isolated_spoofed_platform_zero_hits_still_rejected(monkeypatch):
    """平台错报 + 零命中: 先被平台校验拦截（P2 修复前该组合被放行）。"""
    _patch_child(monkeypatch, mutate=lambda r: r.update(
        profile="thead-ppu", triton_fwd_hits=0, measured_impl="fallback",
        fallback_reason="erf 不可用（triton 依赖缺失）"))
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    assert all("平台不符" in r["error"] for r in records)


def test_cli_real_run_from_repo_root(tmp_path):
    """复审 12-15 P1 跟进的端到端回归: 从仓库根按文档形态执行真实脚本
    （不依赖 PYTHONPATH）, 父进程完成平台解析并跑完用例、写出 JSON。

    native 实现在 cpu 设备可真实计时（无需 P800）; 无栈环境（CI）的
    子进程逐例报导入错误——两种结果都不得出现 _profile 导入崩溃,
    且退出码与 failures 一致。"""
    import os
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = tmp_path / "e2e.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--profile", "p800-kunlunxin",
         "--device", "cpu", "--suite", "core", "--modes", "none",
         "--impls", "native", "--warmup", "1", "--iters", "1",
         "--json-out", str(out)],
        capture_output=True, text=True, timeout=280, cwd=str(ROOT), env=env)
    # 关键回归: 不再是「未开始第一个用例即 ModuleNotFoundError 退出」
    assert out.exists(), f"JSON 未生成: {proc.stderr[-400:]}"
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert len(payload["records"]) == 12
    assert payload["profile"] == "p800-kunlunxin"
    blob = json.dumps(payload, ensure_ascii=False)
    assert "No module named '_profile'" not in blob
    # 严格成功口径（复审 12-16: 测量代码失效不得被无关异常掩盖）:
    # native 直调 PyTorch 后该用例在 CPU 上确定性成功
    assert proc.returncode == 0, proc.stderr[-400:]
    assert payload["failures"] == 0
    for r in payload["records"]:
        assert "error" not in r, r
        latency = r.get("latency_ms")
        # 与脚本 _validate_record 同口径: 有限正数（复审 12-16: +inf
        # 能通过纯 >0 断言, 必须 math.isfinite）
        assert (isinstance(latency, (int, float)) and not isinstance(latency, bool)
                and math.isfinite(latency) and latency > 0), r


def test_cli_real_run_known_failure_triton_cpu(tmp_path):
    """Exercise the real CLI with a forced dependency error, without JIT.

    A temporary import shim takes precedence over any installed Triton. Its
    unique marker proves that every failure came from this injection.
    """
    import os
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    injection = tmp_path / "dependency_failure"
    injection.mkdir()
    marker = "FLAGOS_TEST_FORCED_TRITON_IMPORT_FAILURE"
    (injection / "triton.py").write_text(
        f"raise ModuleNotFoundError(\"No module named 'triton': {marker}\", name='triton')\n",
        encoding="utf-8")
    env["PYTHONPATH"] = str(injection)
    out = tmp_path / "e2e_fail.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--profile", "p800-kunlunxin",
         "--device", "cpu", "--suite", "pr77", "--modes", "none",
         "--impls", "triton", "--warmup", "1", "--iters", "1",
         "--case-timeout", "10",
         "--json-out", str(out)],
        capture_output=True, text=True, timeout=280, cwd=str(ROOT), env=env)
    assert out.exists(), f"JSON 未生成: {proc.stderr[-400:]}"
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert proc.returncode != 0
    assert payload["failures"] == len(payload["records"]) == 12
    for r in payload["records"]:
        assert "error" in r and r["error"], r
        assert marker in r["error"], r["error"][:200]
        assert _is_known_child_failure(r["error"]), r["error"][:200]


def _is_known_child_failure(error: str) -> bool:
    """已知失败家族（复审 12-16: 白名单限定具体依赖名, 任何无关模块
    缺失都不得放行——那可能是测量代码自身的导入缺陷）。"""
    # error 经 repr(exc) 落盘, 引号被转义为 \\'——先归一化再匹配
    error = error.replace("\\'", "'")
    if "No module named 'triton'" in error:
        return True                      # 验收的已知依赖: Triton 本体
    if "No CUDA GPUs" in error or re.search(r"CUDA error|cudaError", error):
        return True                      # CUDA 设备族（无设备/驱动错误）
    return False


def test_known_child_failure_family_boundaries():
    """白名单边界: 已知依赖放行, 无关模块缺失与任意异常拒绝。"""
    assert _is_known_child_failure(
        "ValueError: child rc=1; stderr=...ModuleNotFoundError: "
        "No module named 'triton'")
    # repr 转义形态（父进程 error 字段经 repr(exc) 落盘）
    assert _is_known_child_failure(
        "RuntimeError('child rc=1; stderr=...ModuleNotFoundError: "
        "No module named \\'triton\\'')")
    assert _is_known_child_failure(
        "RuntimeError: child rc=1; stderr=...No CUDA GPUs are available")
    # 无关模块缺失（测量代码自身的导入缺陷）→ 拒绝
    assert not _is_known_child_failure(
        "ModuleNotFoundError: No module named 'os_unrelated'")
    assert not _is_known_child_failure("NameError: unrelated_failure")
    assert not _is_known_child_failure("KeyError: 'anything'")
