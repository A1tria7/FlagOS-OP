# C2 采集器纯函数回归（issue #72 复审第 2 点）。
from probes.ascend910_dense_c2 import (PROBE_TOL, _decide_status,
                                       _probe_eval, _stage_split)


def test_missing_window_not_counted_as_generation():
    recs = [{"op": "linear", "pid": 2, "hit_times": [1.0, 2.0]}]
    split = _stage_split(recs, None, runner_pid=1)
    entry = split["linear"]["2"]
    assert entry["generation"] == 0
    assert entry["unknown_window"] == 2


def test_worker_vs_runner_and_window_split():
    recs = [{"op": "linear", "pid": 1, "hit_times": [5.0]},
            {"op": "linear", "pid": 2, "hit_times": [90.0, 150.0, 250.0]}]
    split = _stage_split(recs, [100.0, 200.0], runner_pid=1)
    assert split["linear"]["1"]["runner_probe"] == 1
    assert split["linear"]["2"] == {
        "init_warmup": 1, "generation": 1, "post_gen": 1,
        "runner_probe": 0, "unknown_window": 0, "total": 3}


def _probe(vals, s, injected_vals=None, injected_sum=None):
    baseline = {op: [vals, s] for op in PROBE_TOL}
    injected = {op: [injected_vals or vals,
                     injected_sum if injected_sum is not None else s]
                for op in PROBE_TOL}
    return {"baseline": baseline, "injected": injected}


def test_probe_eval_missing_and_tolerance():
    assert not _probe_eval(None)["all_pass"]
    assert not _probe_eval({"baseline": {}})["all_pass"]
    ok = _probe_eval(_probe([0.0, 1.0], 1.0))
    assert ok["all_pass"]
    bad = _probe_eval(_probe([0.0, 1.0], 1.0,
                             injected_vals=[0.0, 1.5], injected_sum=1.5))
    assert not bad["all_pass"]
    # 复审边界: 四个入口同时空样本不得放行
    empty = _probe_eval(_probe([], 0.0))
    assert not empty["all_pass"]
    assert not empty["complete"]
    assert all(not v["ok"] for v in empty["ops"].values())


def _run(c2_ok=True):
    return {
        "output_match": True,
        "evidence": {"complete": True},
        "expected_ops_present": True,
        "probe_eval": {"all_pass": True},
        "c2_ok": c2_ok,
    }


def test_summary_requires_both_runs_c2_ok():
    verdicts = {"linear": {"verdict": "routing-boundary-no-hit"}}
    summary, status, reasons = _decide_status(
        [_run(c2_ok=False), _run(c2_ok=False)], verdicts)
    assert status == "FAIL"
    assert summary["runs_c2_ok"] is False
    assert any("c2_ok" in r for r in reasons)
    summary, status, reasons = _decide_status(
        [_run(True), _run(True)], verdicts)
    assert status == "PASS" and not reasons
