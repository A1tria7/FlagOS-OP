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
