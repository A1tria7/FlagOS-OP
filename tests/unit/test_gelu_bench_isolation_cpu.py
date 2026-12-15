from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pytest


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
    assert all("零命中" in r["error"] for r in records)
    assert all(r["measured"]["fallback_reason"] ==
               "erf 不可用（triton 依赖缺失）" for r in records)
    assert all(r["error"] != r["measured"].get("latency_ms")
               for r in records)


def test_run_isolated_child_rc_nonzero_still_fails(monkeypatch):
    _patch_child(monkeypatch, rc=3)
    records, failures = BENCH._run_isolated(_NS)
    assert failures == len(records) > 0
    assert all("child rc=3" in r["error"] for r in records)
