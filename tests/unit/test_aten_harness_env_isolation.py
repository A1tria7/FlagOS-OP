# 基线/注入环境隔离回归（issue #72 复审第 2 点）。
import json
import subprocess
from pathlib import Path

from tests.framework_level import _aten_harness as H


def _fake_run(seen, out_path):
    def run(cmd, check, env, cwd):
        seen.append(env)
        Path(cmd[2]).write_text(json.dumps({"output_token_ids": [[1]]}))
    return run


def test_baseline_scrubs_parent_injection_env(monkeypatch, tmp_path):
    for k, v in {"FLAGOS_A1_ATEN_INJECT": "1", "FLAGOS_A1_OPS": "linear",
                 "A1_DISPATCH_KEY": "PrivateUse1",
                 "FLAGOS_C2_COUNT_DIR": "/tmp/parent"}.items():
        monkeypatch.setenv(k, v)
    seen = []
    monkeypatch.setattr(subprocess, "run",
                        _fake_run(seen, tmp_path / "base.json"))
    out = tmp_path / "base.json"
    H._run("m", str(out), inject=False, count_dir=str(tmp_path),
           dispatch_key="PrivateUse1",
           extra_env={"A1_ENGINE_PROBE_OPS": "matmul",
                      "A1_PROBE_DEVICE": "npu:0"})
    env = seen[-1]
    for k in ("FLAGOS_A1_ATEN_INJECT", "FLAGOS_A1_OPS", "A1_DISPATCH_KEY",
              "FLAGOS_C2_COUNT_DIR"):
        assert k not in env, f"baseline 继承了注入变量 {k}"
    assert env["A1_ENGINE_PROBE_OPS"] == "matmul"


def test_identity_requires_runner_and_worker():
    assert H._identity_complete(None, [2]) is False
    assert H._identity_complete(1, []) is False
    assert H._identity_complete("", [2]) is False
    assert H._identity_complete(1, [2]) is True


def test_inject_sets_env(monkeypatch, tmp_path):
    for k in ("FLAGOS_A1_ATEN_INJECT", "FLAGOS_A1_OPS"):
        monkeypatch.delenv(k, raising=False)
    seen = []
    monkeypatch.setattr(subprocess, "run",
                        _fake_run(seen, tmp_path / "inj.json"))
    out = tmp_path / "inj.json"
    H._run("m", str(out), inject=True, count_dir=str(tmp_path),
           dispatch_key="PrivateUse1",
           extra_env={"A1_ENGINE_PROBE_OPS": "matmul"})
    env = seen[-1]
    assert env["FLAGOS_A1_ATEN_INJECT"] == "1"
    assert env["A1_DISPATCH_KEY"] == "PrivateUse1"
    assert env["FLAGOS_C2_COUNT_DIR"] == str(tmp_path)
    assert env["A1_ENGINE_PROBE_OPS"] == "matmul"
