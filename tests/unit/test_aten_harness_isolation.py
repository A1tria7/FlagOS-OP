# harness 基线/注入隔离回归（审阅 2026-12-03 第 2 点）。
#
# 曾回归: 父进程已设 FLAGOS_A1_ATEN_INJECT=1 时, `_run(inject=False)`
# 启动的基线子进程仍继承该变量 → 基线也载入注入逻辑, 零注入口径失真。
# 修复后: 基线子进程的注入类变量显式清除; 计数文件指向基线子目录
# （基线零命中由实测记录）; 父进程已开启注入的用例验证隔离。
#
# 本回归（CPU, mock subprocess.run 截获子进程环境）。
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "framework_level"))

import _aten_harness as H  # noqa: E402

COUNT_ENV_VALUES = list(H.COUNT_ENV.values())


@pytest.fixture
def capturing_run(monkeypatch):
    """mock subprocess.run: 截获每次调用的 env 并写出最小 out_json。

    返回 dict: calls=调用记录列表, fake=fake 函数本体（供测试重新
    设置——泄漏用例后恢复无泄漏行为）。"""
    captured = {"calls": []}

    def fake_run(cmd, check, env, cwd):
        captured["calls"].append({"cmd": cmd, "env": dict(env)})
        out_json = cmd[2]
        Path(out_json).write_text(json.dumps({"output_token_ids": [[1]],
                                              "latency_s": 1.0}))
        return 0

    captured["fake"] = fake_run
    monkeypatch.setattr(H.subprocess, "run", fake_run)
    return captured


def test_baseline_injection_isolated_from_parent_env(
        capturing_run, monkeypatch, tmp_path):
    """父进程已开启注入 → 基线子进程仍不得携带注入变量。"""
    monkeypatch.setenv("FLAGOS_A1_ATEN_INJECT", "1")   # 父进程已开启注入
    monkeypatch.setenv("FLAGOS_TEMPLATES_ROOT", str(ROOT))
    count_dir = tmp_path / "counts"
    count_dir.mkdir()

    base = H._run("/tmp/m.json", str(tmp_path / "base.json"), inject=False,
                  count_dir=str(count_dir), dispatch_key="CUDA")
    inj = H._run("/tmp/m.json", str(tmp_path / "inj.json"), inject=True,
                 count_dir=str(count_dir), dispatch_key="CUDA")

    assert len(capturing_run["calls"]) == 2
    base_env = capturing_run["calls"][0]["env"]
    inj_env = capturing_run["calls"][1]["env"]
    # 基线: 注入类变量全部清除（即使父进程已开启）
    for var in ("FLAGOS_A1_ATEN_INJECT", "FLAGOS_TEMPLATES_ROOT",
                "A1_DISPATCH_KEY", "FLAGOS_C2_COUNT_DIR"):
        assert var not in base_env, f"基线泄漏 {var}"
    for var in COUNT_ENV_VALUES:
        assert "/base/" in base_env.get(var, ""), \
            f"基线计数未指向 base 子目录: {var}={base_env.get(var)}"
    # 注入计数指向注入目录本体（分列口径）
    assert not "/base/" in inj_env[H.COUNT_ENV["linear"]]
    # 注入: 注入类变量齐备 + 计数指向注入目录
    assert inj_env["FLAGOS_A1_ATEN_INJECT"] == "1"
    assert inj_env[H.COUNT_ENV["linear"]].startswith(str(count_dir))
    _ = base, inj


def test_run_real_vllm_records_baseline_counts(
        capturing_run, monkeypatch, tmp_path):
    """run_real_vllm 的结果携带基线实测计数（缺席/空 = 零命中）。"""
    monkeypatch.setenv("FLAGOS_A1_ATEN_INJECT", "1")
    profile = type("P", (), {"name": "p800-kunlunxin-gems5",
                             "dispatch_key": "CUDA"})()
    # CI 无 tokenizers: mock 模型构建（本测试只验证编排与 env 隔离）
    monkeypatch.setattr(H, "ensure_model", lambda: "/tmp/fake_model")
    # 模拟基线子进程写入计数（经 fake subprocess 的 env 拿到路径）:
    # 基线计数 > 0 = 注入泄漏 → 验收必须失败（审阅 2026-12-05 第 1 点:
    # "空字典也通过"的旧测试检不出该错误）
    def leaking_run(cmd, check, env, cwd):
        count_file = Path(env[H.COUNT_ENV["linear"]] + f".{os.getpid()}")
        count_file.parent.mkdir(parents=True, exist_ok=True)
        count_file.write_text(json.dumps({"hits": 3}))
        Path(cmd[2]).write_text(json.dumps({"output_token_ids": [[1]],
                                            "latency_s": 1.0}))
        return 0
    monkeypatch.setattr(H.subprocess, "run", leaking_run)
    r = H.run_real_vllm(profile)
    assert r["baseline_counts"].get("linear") == 3, r["baseline_counts"]
    assert r["baseline_zero_injection"] is False
    assert r["ok"] is False, "基线命中 > 0 必须判验收失败"

    # 正常情形（无泄漏）: 基线计数缺席 = 零命中 → 通过
    monkeypatch.setattr(H.subprocess, "run", capturing_run["fake"])
    r2 = H.run_real_vllm(profile)
    # 零注入口径成立（ok 的另一半依赖注入命中, 本 mock 不产出——由
    # 真实 C2 采集覆盖）
    assert r2["baseline_zero_injection"] is True
    assert r2["baseline_counts"] == {}
