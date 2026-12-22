"""sigmoid 真实 vLLM C2 的生成阶段证据与环境隔离回归测试。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, relative: str):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


C2 = _load("sigmoid_c2_contract", "ops/sigmoid/script/c2_real_vllm.py")
HARNESS = _load("sigmoid_c2_harness", "tests/framework_level/_aten_harness.py")


def _run(run_id: str, *, injected: bool, pid: int) -> dict:
    return {
        "runner_pid": pid,
        "run_id": run_id,
        "injection_enabled": injected,
        "expected_request_count": 2,
        "generated_request_count": 2,
        "generated_token_count": 3,
        "generation_started_at": 10.0,
        "generation_finished_at": 20.0,
        "generate_window": [10.0, 20.0],
        "visible_devices": "2",
        "logical_device": "cuda:0",
        "tensor_parallel_size": 1,
        "seed": 20260823,
        "use_flaggems": "0",
        "output_token_ids": [[1, 2], [3]],
    }


def _good_result() -> dict:
    return {
        "output_match": True,
        "runtime_config": {
            "visible_devices": "2",
            "logical_device": "cuda:0",
            "tensor_parallel_size": 1,
            "seed": 20260823,
            "use_flaggems": "0",
        },
        "counts": {"sigmoid": 2},
        "runs": {
            "baseline": _run("baseline-run", injected=False, pid=100),
            "injected": _run("injected-run", injected=True, pid=200),
        },
        "sigmoid_counter_records": [{
            "op": "sigmoid",
            "run_id": "injected-run",
            "pid": 300,
            "hits": 2,
            "hit_times": [12.0, 13.0],
        }],
        "sigmoid_counter_errors": [],
        "sigmoid_consumer": [{
            "type": "consume",
            "injected": True,
            "consumer_type": "sampler_logits",
            "consumer": "vllm.v1.sample.Sampler.forward",
            "phase": "generation",
            "run_id": "injected-run",
            "pid": 300,
            "timestamp": 12.5,
        }],
        "sigmoid_consumer_errors": [],
        "baseline_counter_records": [],
        "baseline_counter_errors": [],
        "baseline_consumer_records": [{
            "type": "consume",
            "consumer_type": "sampler_logits",
            "consumer": "vllm.v1.sample.Sampler.forward",
            "phase": "generation",
            "injected": False,
            "run_id": "baseline-run",
            "pid": 101,
            "timestamp": 12.5,
        }],
        "baseline_consumer_errors": [],
    }


def test_generation_evidence_with_matching_run_pid_and_consumer_passes():
    acceptance = C2.validate_c2_result(_good_result())
    assert acceptance["passed"] is True
    assert acceptance["generation_hits"] == 2
    assert acceptance["matched_consumer_records"] == 1


def test_empty_outputs_cannot_pass_with_positive_process_hits():
    result = _good_result()
    for run in result["runs"].values():
        run["generated_request_count"] = 0
        run["generated_token_count"] = 0
        run["output_token_ids"] = []
    acceptance = C2.validate_c2_result(result)
    assert acceptance["passed"] is False
    assert any("generated 0/2 requests" in error
               for error in acceptance["errors"])


def test_matching_tokens_require_native_sampler_evidence():
    for change in ({"injected": True}, {"run_id": "wrong"},
                   {"pid": 100}, {"timestamp": 21}, {"pid": None}):
        result = _good_result()
        result["baseline_consumer_records"][0].update(change)
        assert not C2.validate_c2_result(result)["passed"]
    for change in ({"baseline_consumer_records": []},
                   {"baseline_counts": {"sigmoid": 1}}):
        assert not C2.validate_c2_result({**_good_result(), **change})["passed"]


def test_runner_registration_without_hits_is_not_a_generation_call():
    result = _good_result()
    result["sigmoid_counter_records"].append({
        "op": "sigmoid", "run_id": "injected-run", "pid": 200,
        "hits": 0, "hit_times": [],
    })
    assert C2.validate_c2_result(result)["passed"]
    result["sigmoid_counter_records"][-1].update(hits=1, hit_times=[12.0])
    assert not C2.validate_c2_result(result)["passed"]


def test_initialization_hits_do_not_count_as_generation_hits():
    result = _good_result()
    result["sigmoid_counter_records"][0].update({
        "hits": 2,
        "hit_times": [8.0, 9.0],
    })
    acceptance = C2.validate_c2_result(result)
    assert acceptance["passed"] is False
    assert acceptance["generation_hits"] == 0
    assert any("no sigmoid hit increment" in error
               for error in acceptance["errors"])


def test_unrelated_consumer_run_and_pid_cannot_satisfy_acceptance():
    result = _good_result()
    result["sigmoid_consumer"][0].update({
        "run_id": "someone-else",
        "pid": 999,
    })
    acceptance = C2.validate_c2_result(result)
    assert acceptance["passed"] is False
    assert acceptance["matched_consumer_records"] == 0
    assert any("run_id mismatch" in error for error in acceptance["errors"])
    assert any("pid has no generation hit" in error
               for error in acceptance["errors"])


def test_corrupt_or_missing_key_evidence_fails_closed():
    result = _good_result()
    result["sigmoid_consumer_errors"] = ["line 2: broken JSON"]
    del result["sigmoid_counter_records"][0]["run_id"]
    acceptance = C2.validate_c2_result(result)
    assert acceptance["passed"] is False
    assert any("sigmoid_consumer_errors" in error
               for error in acceptance["errors"])
    assert any("counter[0]: run_id mismatch" in error
               for error in acceptance["errors"])


def test_corrupt_jsonl_is_reported_instead_of_silently_dropped(tmp_path):
    evidence = tmp_path / "consumer.jsonl"
    evidence.write_text(
        '{"type": "consume"}\n{broken\n', encoding="utf-8")
    records, errors = HARNESS._jsonl_evidence(str(evidence))
    assert records == [{"type": "consume"}]
    assert len(errors) == 1
    assert "line 2" in errors[0]


def test_baseline_injection_or_counter_evidence_is_rejected():
    result = _good_result()
    result["runs"]["baseline"]["injection_enabled"] = True
    result["baseline_counter_records"] = [{"hits": 1}]
    acceptance = C2.validate_c2_result(result)
    assert acceptance["passed"] is False
    assert any("baseline inherited injection" in error
               for error in acceptance["errors"])
    assert any("baseline produced injected counter" in error
               for error in acceptance["errors"])


def test_effective_runtime_configuration_mismatch_is_rejected():
    result = _good_result()
    result["runs"]["injected"]["tensor_parallel_size"] = 2
    acceptance = C2.validate_c2_result(result)
    assert acceptance["passed"] is False
    assert "injected: effective tensor_parallel_size mismatch" in \
        acceptance["errors"]


def test_run_clears_parent_injection_and_isolates_count_directories(
        tmp_path, monkeypatch):
    captured = []

    def fake_run(cmd, *, check, env, cwd):
        captured.append(env)
        Path(cmd[2]).write_text(json.dumps({"ok": True}), encoding="utf-8")

    monkeypatch.setattr(HARNESS.subprocess, "run", fake_run)
    monkeypatch.setenv("FLAGOS_A1_ATEN_INJECT", "1")
    monkeypatch.setenv("A1_SIGMOID_COUNT_FILE", "/stale/count")

    base_dir = tmp_path / "baseline"
    inject_dir = tmp_path / "injected"
    base_dir.mkdir()
    inject_dir.mkdir()
    HARNESS._run("model", str(tmp_path / "base.json"), inject=False,
                 count_dir=str(base_dir), dispatch_key="CUDA",
                 run_id="base-run")
    HARNESS._run("model", str(tmp_path / "inject.json"), inject=True,
                 count_dir=str(inject_dir), dispatch_key="CUDA",
                 run_id="inject-run")

    baseline, injected = captured
    assert "FLAGOS_A1_ATEN_INJECT" not in baseline
    assert "FLAGOS_C2_COUNT_DIR" not in baseline
    assert baseline["FLAGOS_C2_RUN_ID"] == "base-run"
    assert baseline["A1_SIGMOID_COUNT_FILE"] == str(base_dir / "base" / "sigmoid")
    assert injected["FLAGOS_A1_ATEN_INJECT"] == "1"
    assert injected["FLAGOS_C2_COUNT_DIR"] == str(inject_dir)
    assert injected["FLAGOS_C2_RUN_ID"] == "inject-run"
    assert injected["A1_SIGMOID_COUNT_FILE"] == str(inject_dir / "sigmoid")


def test_run_real_vllm_honors_explicit_single_card_runtime(
        tmp_path, monkeypatch):
    class Profile:
        name = "p800-kunlunxin-gems5"
        visible_devices = "1,2"
        dispatch_key = "CUDA"
        framework = {
            "tensor_parallel_size": 2,
            "distributed_executor_backend": "mp",
            "seed": 7,
        }

    captured = []

    def fake_run(model, out_json, **kwargs):
        captured.append(kwargs)
        return {
            "runner_pid": 100 + len(captured),
            "output_token_ids": [[1]],
            "generate_window": [1.0, 2.0],
        }

    monkeypatch.setattr(HARNESS, "ensure_model", lambda: str(tmp_path))
    monkeypatch.setattr(HARNESS, "_run", fake_run)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("FLAGOS_C2_TP", "1")
    monkeypatch.setenv("FLAGOS_C2_LOGICAL_DEVICE", "cuda:0")
    monkeypatch.setenv("FLAGOS_C2_SEED", "20260823")
    monkeypatch.setenv("FLAGOS_C2_USE_FLAGGEMS", "0")
    monkeypatch.setenv("FLAGOS_A1_OPS", "sigmoid")
    monkeypatch.setenv("FLAGOS_A1_IMPL", "triton")

    result = HARNESS.run_real_vllm(Profile())

    assert result["runtime_config"]["visible_devices"] == "2"
    assert result["runtime_config"]["tensor_parallel_size"] == 1
    assert result["runtime_config"]["logical_device"] == "cuda:0"
    assert result["runtime_config"]["seed"] == 20260823
    assert result["runtime_config"]["use_flaggems"] == "0"
    assert "FLAGOS_A1_IMPL" not in captured[0]["extra_env"]
    assert captured[1]["extra_env"]["FLAGOS_A1_IMPL"] == "triton"
    assert (captured[0]["extra_env"]["A1_SIGMOID_EVIDENCE_FILE"]
            != captured[1]["extra_env"]["A1_SIGMOID_EVIDENCE_FILE"])
    for call in captured:
        assert call["extra_env"]["A1_SIGMOID_CONSUMER"] == "sampler_logits"
        assert call["extra_env"]["CUDA_VISIBLE_DEVICES"] == "2"
        assert call["extra_env"]["A1_VLLM_TP"] == "1"
        assert call["extra_env"]["FLAGOS_C2_LOGICAL_DEVICE"] == "cuda:0"
        assert call["extra_env"]["A1_VLLM_SEED"] == "20260823"
        assert call["extra_env"]["USE_FLAGGEMS"] == "0"


def test_non_sigmoid_keeps_existing_profile_and_both_probes(monkeypatch):
    profile = type("P", (), {"name": "ascend910", "dispatch_key": "PrivateUse1"})()
    seen = []

    def capture(cmd, *, check, env, cwd):
        seen.append(env)
        Path(cmd[2]).write_text(json.dumps({"output_token_ids": [[1]]}))

    monkeypatch.setattr(HARNESS, "ensure_model", lambda: "tiny")
    monkeypatch.setattr(HARNESS.subprocess, "run", capture)
    monkeypatch.setenv("FLAGOS_A1_OPS", "matmul")
    monkeypatch.setenv("A1_ENGINE_PROBE_OPS", "matmul")
    monkeypatch.setenv("A1_PROBE_DEVICE", "npu:0")
    monkeypatch.setenv("FLAGOS_C2_TP", "ignored")
    monkeypatch.setenv("A1_SIGMOID_CONSUMER", "sampler_logits")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("USE_FLAGGEMS", raising=False)
    result = HARNESS.run_real_vllm(profile)
    assert result["runtime_config"] == {}
    assert len(seen) == 2
    for env in seen:
        assert "CUDA_VISIBLE_DEVICES" not in env
        assert "USE_FLAGGEMS" not in env
        assert "A1_SIGMOID_CONSUMER" not in env
        assert env["A1_ENGINE_PROBE_OPS"] == "matmul"
        assert env["A1_PROBE_DEVICE"] == "npu:0"
