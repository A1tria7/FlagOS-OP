"""Acceptance + offline replay for the fixed MLU Gemma3n Matmul experiment."""
from __future__ import annotations

from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from common.perf import classify_delta
from ops.matmul.test.mlu_worker import digest
from ops.matmul.test.real_model import compare_outputs, source_identity
from ops.matmul.test.real_model_runner import PROMPTS
from scripts.c2_acceptance import decide

NAMES = ("baseline", "baseline_repeat", "injected")
PHASES = ["warmup", "correctness"] + ["measured"] * 5
FILES = ("register.py", "kernel/backends/mlu590.py", "kernel/_shape.py",
         "test/real_model.py", "test/real_model_runner.py", "test/prepare_c2_model.py",
         "test/mlu_worker.py", "test/mlu_c2.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def validate_outputs(record):
    windows = record["windows"]
    require([w["phase"] for w in windows] == PHASES, "missing generation phase")
    previous = 0
    for w in windows:
        require(previous < w["start"] < w["end"] and w["seconds"] > 0 and
                abs(w["end"] - w["start"] - w["seconds"]) < .001, "bad time window")
        previous = w["end"]
        rows = w["results"]
        require([r["prompt_token_ids"] for r in rows] == PROMPTS and
                len(set(r["request_id"] for r in rows)) == len(PROMPTS), "prompt coverage")
        for r in rows:
            ids = r["output_token_ids"]
            require(len(ids) == 4 and all(type(i) is int and 0 <= i < 256 for i in ids)
                    and r["finish_reason"] == "length", "invalid generation")
            plp = r["prompt_logprobs"]
            require(len(plp) == len(r["prompt_token_ids"]) - 1 and
                    all(math.isfinite(v) for v in plp), "invalid prompt logprobs")


def compare(base, candidate):
    validate_outputs(candidate)
    anchor = dict(base, results=base["windows"][1]["results"])
    diffs = []
    prompt_errors = []
    for w in candidate["windows"]:
        diffs.append(compare_outputs(anchor, dict(candidate, results=w["results"]), vocab_size=256))
        for a, b in zip(anchor["results"], w["results"]):
            prompt_errors.extend(abs(x - y) for x, y in zip(a["prompt_logprobs"],
                                                           b["prompt_logprobs"]))
    return dict(exact=all(d["exact_token_sequences"] == len(PROMPTS) for d in diffs),
                passed=all(d["passed"] for d in diffs),
                max_abs_diff=max(d["max_abs_logprob_error"] for d in diffs),
                logprobs=sum(d["logprobs_compared"] for d in diffs),
                prompt_max=max(prompt_errors), prompt_logprobs=len(prompt_errors))


def audit_worker(folder, record, inject, sources):
    log = (folder / "engine.log").read_text(encoding="utf8", errors="replace")
    pids = set(map(int, re.findall(r"EngineCore(?:_\w+)? pid=(\d+)\)", log)))
    require(len(pids) == 1 and record["driver_pid"] not in pids, "engine PID missing or driver")
    pid, = pids
    require({p.name for p in folder.glob("worker.*.jsonl")} == {f"worker.{pid}.jsonl"}
            and {p.name for p in folder.glob("aten.*")} == {f"aten.{pid}"}, "unexpected shards")
    events = [json.loads(s) for s in (folder / f"worker.{pid}.jsonl").read_text().splitlines()]
    require(all(e["pid"] == pid for e in events), "wrong event PID")
    init = events[0]
    require(init["kind"] == "init" and init["injection"] is inject and
            init["visible"] == record["MLU_VISIBLE_DEVICES"] and
            init["sources"] == {Path(p).name: sources[p] for p in
                                ("register.py", "test/mlu_worker.py", "kernel/backends/mlu590.py")},
            "worker identity mismatch")
    registered = [e["keys"] for e in events if e["kind"] == "registered"]
    require(registered == ([["AutogradPrivateUse1", "PrivateUse1"]] if inject else []),
            "dispatch registration mismatch")
    stacks = {e["site"]: e["stack"] for e in events if e["kind"] == "stack"}
    calls = [e for e in events if e["kind"] == "matmul"]
    require((folder / f"aten.{pid}").read_bytes() == b"1" * len(calls)
            and [e["n"] for e in calls] == list(range(1, len(calls)+1)), "count mismatch")
    require(inject or not calls, "baseline hit")
    totals, by_window = Counter(), []
    for window in record["windows"]:
        current = Counter()
        for e in calls:
            if not window["start"] <= e["start"] < window["end"]:
                continue
            require(e["start"] <= e["time"] <= window["end"], "cross-window call")
            frames = stacks[e["site"]]
            names = {n for _, n, _ in frames}
            require(not any("dummy" in n or "profile" in n for n in names), "warmup or probe")
            a, b = e["shape"]
            require(e["device"] == "mlu:0" and e["dtype"] == "torch.bfloat16"
                    and e["inference"] and e["key"] == "PrivateUse1"
                    and e["backend"] == "ops.matmul.kernel.backends.mlu590.matmul_mlu"
                    and e["launches"] == 1 and e["output"] == a, "wrong route or fallback")
            model = {n for f, n, _ in frames if f.endswith("/vllm/model_executor/models/gemma3n.py")}
            if "predict" in model:
                require("execute_model" in names and a == [b[0], 256, 4]
                        and b[1:] == [4, 4], "unexpected AltUp path")
                counts = e["scheduled"]
                if not counts:
                    stage = "unsplit"
                elif min(counts) > 1:
                    stage = "prefill"
                elif max(counts) == 1:
                    stage = "decode"
                else:
                    stage = "mixed"
                current["predict_" + stage] += 1
            else:
                require("compute_logits" in model and b == [256, 256] and a[1:] == [256],
                        "wrong model path")
                require("_get_prompt_logprobs_dict" in names or "execute_model" in names,
                        "not a generation call")
                current["prompt_logits" if "_get_prompt_logprobs_dict" in names else "logits"] += 1
        require(not inject or any(k.startswith("predict_") for k in current), "missing phase hits")
        by_window.append(dict(current))
        totals[window["phase"]] += sum(current.values())
    return dict(pid=pid, driver_pid=record["driver_pid"], by_window=by_window,
                phases=dict(totals), outside=len(calls)-sum(totals.values()), total=len(calls))


def timing(record):
    seconds = [w["seconds"] for w in record["windows"] if w["phase"] == "measured"]
    return dict(seconds=seconds, median=statistics.median(seconds),
                tokens_per_s=4 * len(PROMPTS) * len(seconds) / sum(seconds),
                cv=statistics.pstdev(seconds) / statistics.mean(seconds))


def evaluate(root):
    config = read(root / "config.json")
    records, workers, checks, timings = {}, {}, {}, {}
    base = None
    for name in NAMES:
        folder = root / name
        require(read(folder / "process.json")["rc"] == 0, name + " process failure")
        r = records[name] = read(folder / "llm.json")
        require(r["driver_pid"] == read(folder / "process.json")["pid"], "wrong driver")
        require(r["platform"] == "MLUPlatform" and r["device_count"] == 1
                and r["engine_config"]["tensor_parallel_size"] == 1
                and r["engine_config"]["dtype"] == "bfloat16"
                and r["model_manifest"] == config["model"], "wrong model or platform")
        if base is None:
            base = r
        for k in ("packages", "sampling", "MLU_VISIBLE_DEVICES", "installed_source_sha256"):
            require(r[k] == base[k], "runtime mismatch: " + k)
        workers[name] = audit_worker(folder, r, name == "injected", config["sources"])
        checks[name] = compare(base, r)
        timings[name] = timing(r)
    require(len({w[k] for w in workers.values() for k in ("pid", "driver_pid")}) == 6,
            "shared process")
    corr = all(c["passed"] for c in checks.values())
    prompt = max(c["prompt_max"] for c in checks.values())
    # Predeclared within-run gate: compare to the faster native median.
    native = min(timings[n]["median"] for n in NAMES[:2])
    delta = timings["injected"]["median"] / native - 1
    w = workers["injected"]
    total = w["total"] - w["outside"]
    phases = w["phases"]
    result = dict(
        baseline=dict(rc=0, ok=True), baseline_repeat=dict(rc=0, ok=True),
        inject=dict(rc=0, ok=True), workers=workers, comparisons=checks,
        forward_hits=total - phases["warmup"],
        hit_attribution={"by_role": {"engine/worker": phases}},
        hit_attribution_check=dict(hits_total=total, phase_attributed_total=sum(phases.values()),
                                   consistent=total == sum(phases.values())),
        correctness=dict(evidence_complete=True, correctness_verdict="PASS" if corr else "FAIL",
                         prompt_logprob_same_path={"max_abs_diff": prompt}),
        perf=dict(runs=timings, delta=delta, gate_verdict=classify_delta(delta, .20, .30),
                  rule="scripts/perf_compare.py defaults, vs faster native median"),
        identity=config, packages=base["packages"], engine_config=base["engine_config"],
        installed_source_sha256=base["installed_source_sha256"], sampling=base["sampling"],
        tokens={n: [a["output_token_ids"] for a in r["windows"][1]["results"]]
                for n, r in records.items()})
    result.update(decide(result, mode="accept"))
    return result


def collect(args, manifest):
    folder = args.out_dir.resolve()
    model = args.model.resolve()
    require(args.tensor_parallel_size == 1 and args.dtype == "bfloat16", "use TP=1 BF16")
    require(manifest["architecture"] == "Gemma3nForCausalLM" and
            manifest["weights"] == "fixed random, NOT pretrained" and
            manifest["seed"] == 20261104 and "model.safetensors" in manifest["files"]
            and read(model / "config.json")["vocab_size"] == 256, "unexpected checkpoint")
    require(os.environ.get("MLU_VISIBLE_DEVICES", "").isdigit(), "select one physical MLU")
    identity = source_identity(args.base_commit)
    require(identity["base_commit"], "missing Git base")
    folder.mkdir(parents=True, exist_ok=True)

    def hashes():
        return {f: digest(ROOT / "ops/matmul" / f) for f in FILES}

    sources = hashes()
    write(folder / "config.json", dict(**identity, sources=sources, model=manifest,
                                       profile="cambricon-matmul-c2", backend="mlu590",
                                       register_key="AutogradPrivateUse1", inference_key="PrivateUse1"))
    for name in NAMES:
        out = folder / name
        out.mkdir()
        env = os.environ.copy()
        for k in ("A1_MATMUL_COUNT_FILE", "MATMUL_A1_TRACE_FILE", "MATMUL_A1_TRACE_MARKER",
                  "FLAGOS_A1_IMPL", "FLAGOS_A1_ENABLE"):
            env.pop(k, None)
        env.update(MATMUL_MLU_AUDIT=str(out), MATMUL_MLU_A1=str(int(name == "injected")),
                   PYTHONPATH=os.pathsep.join((str(ROOT), env.get("PYTHONPATH", ""))),
                   VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_ENABLE_V1_MULTIPROCESSING="1")
        cmd = [sys.executable, str(Path(__file__).with_name("real_model_runner.py")),
               "--model", str(model), "--profile", "mlu590", "--out", str(out / "llm.json"),
               "--dtype", args.dtype, "--tensor-parallel-size", "1", "--memory-utilization", "0.15"]
        print(name, cmd, flush=True)
        with (out / "engine.log").open("x") as log:
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    cwd=ROOT, start_new_session=True)
            try:
                rc = proc.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                rc = proc.wait()
        write(out / "process.json", dict(rc=rc, pid=proc.pid, command=cmd))
        if rc:
            write(folder / "summary.json", decide({"baseline" if name != "injected" else "inject":
                                                    dict(rc=rc, ok=False)}))
            return 2
        r = read(out / "llm.json")
        require(r["driver_pid"] == proc.pid and sources == hashes(), "source or driver changed")
        require(all(digest(model / k) == v for k, v in manifest["files"].items()), "model changed")
        validate_outputs(r)
        if name == "baseline_repeat":
            repeat = compare(read(folder / "baseline/llm.json"), r)
            require(repeat["passed"] and repeat["prompt_max"] <= .5, "unstable native runs")
    result = evaluate(folder)
    write(folder / "summary.json", result)
    print(result["acceptance_status"], result["failed_checks"], flush=True)
    return result["exit_code"]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Offline acceptance replay, no device required")
    parser.add_argument("folder", type=Path)
    root = parser.parse_args().folder
    report = evaluate(root)
    require(report == read(root / "summary.json"), "offline summary mismatch")
    print(report["acceptance_status"], report["failed_checks"])
    raise SystemExit(report["exit_code"])
