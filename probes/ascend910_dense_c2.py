#!/usr/bin/env python3
"""Ascend 910 稠密组七入口真实 vLLM-Ascend C2 证据采集（issue #72）。

两个真实 consumer:
  - SmolLM2-135M（Llama 结构: RMSNorm + SiLU + fused attention）——
    自然消费 linear / matmul / softmax（采样路径）;
  - tiny GPT-2（LayerNorm + GELU + 原生 attention）——自然消费
    layer_norm / native_layer_norm / gelu / softmax。

判定与归因（复用 scripts/c2_acceptance.py 口径）:
  - baseline/injected 双跑 token 逐位一致（必需）;
  - EngineCore worker 命中按 generate_window 三段归因
    （init/warmup、generation、post）;
  - 有生成阶段命中 → 该入口真实消费; 仅 warmup/init 命中 →
    routing-boundary（模型/引擎绕过该入口, 附实际路由）;
  - 0 命中 → routing-boundary（说明实际路由）;
  - 采集成功 ≠ 验收通过: 本脚本输出逐入口判定, 仅 token 不一致会
    直接 FAIL。

用法:
  python3 probes/ascend910_dense_c2.py \
      --smollm2 /path/to/SmolLM2-135M --gpt2 /tmp/flagos_tiny_gpt2
输出: probes/out/ascend910_dense_c2.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT / "tests" / "framework_level")):
    if p not in sys.path:
        sys.path.insert(0, p)

OPS = ["linear", "layer_norm", "native_layer_norm", "matmul",
       "softmax", "_softmax", "gelu"]
DEFAULT_MODEL = (
    "/root/.cache/huggingface/hub/models--HuggingFaceTB--SmolLM2-135M/"
    "snapshots/93efa2f097d58c2a74874c7e644dbc9b0cee75a2")

_ROUTING_NOTE = {
    "gelu": "SmolLM2 hidden_act=silu（未消费 gelu）; tiny GPT-2 消费",
    "layer_norm": "SmolLM2 为 LlamaRMSNorm（aten::rms_norm）; tiny GPT-2 消费",
    "native_layer_norm": "同上（公开入口经 layer_norm/native_layer_norm 成对）",
    "_softmax": "vLLM-Ascend attention 走融合后端, 采样经 aten::softmax.int; "
                "原语入口在引擎生成窗口未命中",
    "softmax": "vLLM v1 采样路径; 两模型引擎命中 3 均在预热/初始化，生成窗口 0",
    "matmul": "vLLM 注意力走融合后端; 引擎内其余 matmul 路径命中",
}


def _setup_env(device: str) -> None:
    env = os.environ
    env.setdefault("VLLM_PLUGINS", "ascend")
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    env.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
    env.setdefault("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.0.0")
    env.setdefault("HCCL_VERIFY", "0")
    env.setdefault("ASCEND_RT_VISIBLE_DEVICES", device)
    parts = [
        str(ROOT / "injection"), "/vllm-workspace/vllm-ascend",
        "/usr/local/Ascend/cann-9.0.0/python/site-packages",
        "/usr/local/Ascend/cann-9.0.0/opp/built-in/op_impl/ai_core/tbe",
        "/usr/local/Ascend/ascend-toolkit/latest/python/site-packages",
        str(ROOT),
    ]
    env["PYTHONPATH"] = ":".join(parts + [p for p in [env.get("PYTHONPATH")]
                                          if p])
    env["FLAGOS_A1_OPS"] = ",".join(OPS)
    env["A1_DISPATCH_KEY"] = "PrivateUse1"
    env["FLAGOS_C2_DUMP_INTERVAL_S"] = "0.25"   # 默认节流, 不污染计时
    # 引擎内定向探针: 模型未自然消费的入口, 在真实引擎进程内以真实
    # 激活形态直调（baseline/injected 同输入输出对照 + runner 命中归因）。
    env["A1_ENGINE_PROBE_OPS"] = "native_layer_norm,matmul,softmax,_softmax"
    env["A1_PROBE_DEVICE"] = "npu:0"


def _stage_split(hit_records, window, runner_pid):
    split = {}
    w0, w1 = (window or [None, None])
    for rec in hit_records or []:
        op = rec.get("op")
        pid = rec.get("pid")
        if not op or pid is None:
            continue
        entry = split.setdefault(op, {}).setdefault(
            str(pid), {"init_warmup": 0, "generation": 0, "post_gen": 0,
                       "runner_probe": 0, "unknown_window": 0, "total": 0})
        for t in rec.get("hit_times") or []:
            entry["total"] += 1
            if runner_pid is not None and pid == runner_pid:
                entry["runner_probe"] += 1
            elif w0 is None or w1 is None:
                # 复审 #72 第 2 点：缺生成窗口不得默认计入 generation
                entry["unknown_window"] += 1
            elif t < w0:
                entry["init_warmup"] += 1
            elif t <= w1:
                entry["generation"] += 1
            else:
                entry["post_gen"] += 1
    return split


def _engine_hits(split, op, runner_pid):
    engine = generation = 0
    for pid, w in (split.get(op) or {}).items():
        if runner_pid is not None and str(pid) == str(runner_pid):
            continue
        engine += w["init_warmup"] + w["generation"] + w["post_gen"]
        generation += w["generation"]
    return engine, generation


PROBE_TOL = {"native_layer_norm": 0.0, "matmul": 0.0,
             "softmax": 1e-2, "_softmax": 1e-2}


def _probe_eval(probe) -> dict:
    """定向探针数值判定（复审 #72 第 2 点）。

    预先声明容差: matmul/native_layer_norm 要求逐位（0.0）；
    softmax/_softmax 半精度组合与 fused 的末位量化差按 1e-2 abs 判定。
    任一字段缺失或超差 → all_pass=False（不因调用返回而放行）。
    """
    if not probe:
        return {"complete": False, "all_pass": False,
                "reason": "probe 缺失"}
    out = {"complete": True, "ops": {}, "all_pass": True}
    for op, tol in PROBE_TOL.items():
        b = (probe.get("baseline") or {}).get(op)
        i = (probe.get("injected") or {}).get(op)
        if not (isinstance(b, list) and isinstance(i, list)
                and len(b) == 2 and len(i) == 2
                and isinstance(b[0], list) and isinstance(i[0], list)):
            out["ops"][op] = {"ok": False, "error": "字段缺失/形状不符"}
            out["complete"] = False
            out["all_pass"] = False
            continue
        vals = b[0]
        ivals = i[0]
        if len(vals) == 0 or len(ivals) == 0:
            out["ops"][op] = {"ok": False, "error": "空探针样本"}
            out["complete"] = False
            out["all_pass"] = False
            continue
        if len(vals) != len(ivals):
            out["ops"][op] = {"ok": False, "error": "元素数不一致"}
            out["all_pass"] = False
            continue
        max_abs = max(abs(float(x) - float(y)) for x, y in zip(vals, ivals))
        sum_abs = abs(float(b[1]) - float(i[1]))
        ok = max_abs <= tol and sum_abs <= max(tol, 1e-3)
        out["ops"][op] = {"ok": ok, "tol": tol, "max_abs": max_abs,
                          "sum_abs": sum_abs}
        out["all_pass"] = out["all_pass"] and ok
    return out


def _decide_status(runs, verdicts) -> tuple:
    """汇总判定（纯函数；复审 #72：两次运行 c2_ok 都必须为真）。"""
    present = [r for r in runs if "skipped" not in r]
    all_present = bool(runs) and len(present) == len(runs)
    token_ok = all_present and all(r.get("output_match") for r in present)
    evidence_ok = all_present and all(
        r.get("evidence", {}).get("complete")
        and r.get("expected_ops_present") for r in present)
    probe_ok = all_present and all(
        r.get("probe_eval", {}).get("all_pass") for r in present)
    c2_ok = all_present and all(r.get("c2_ok") for r in present)
    summary = {
        "tokens_match_all": bool(token_ok),
        "evidence_complete": bool(evidence_ok),
        "probe_pass": bool(probe_ok),
        "runs_c2_ok": bool(c2_ok),
        "generation_consumed": [op for op, v in verdicts.items()
                                if v["verdict"] == "PASS-generation"],
        "routing_boundary": [op for op, v in verdicts.items()
                             if v["verdict"].startswith("routing-boundary")],
    }
    reasons = [reason for reason, cond in (
        ("tokens mismatch", token_ok),
        ("evidence incomplete/missing model/expected ops missing",
         evidence_ok),
        ("directed probe out of tolerance/missing", probe_ok),
        ("one or both runs c2_ok=false", c2_ok),
    ) if not cond]
    ok = not reasons
    return summary, ("PASS" if ok else "FAIL"), reasons


def _run_one(profile, model_path: str) -> dict:
    os.environ["FLAGOS_MODEL_PATH"] = model_path
    from _aten_harness import run_real_vllm

    r = run_real_vllm(profile)
    split = _stage_split(r.get("hit_records"), r.get("generate_window"),
                         r.get("runner_pid"))
    per_op = {}
    for op in OPS:
        engine, generation = _engine_hits(split, op, r.get("runner_pid"))
        per_op[op] = {
            "counts": r.get("counts", {}).get(op, 0),
            "engine_hits": engine,
            "generation_hits": generation,
            "attribution": split.get(op),
        }
    registered = set(r.get("counts") or {})
    expected_present = set(OPS) <= registered
    return {
        "model": model_path,
        "registered_ops": sorted(registered),
        "expected_ops_present": expected_present,
        "ok": r.get("ok"),
        "c2_ok": r.get("c2_ok"),
        "output_match": r.get("output_match"),
        "tokens": r.get("tokens"),
        "generate_window": r.get("generate_window"),
        "runner_pid": r.get("runner_pid"),
        "latency_s": r.get("latency_s"),
        "counts": r.get("counts"),
        "baseline_counts": r.get("baseline_counts"),
        "evidence": r.get("evidence"),
        "probe": r.get("probe"),
        "probe_eval": _probe_eval(r.get("probe")),
        "per_op": per_op,
    }


def _git_status() -> str:
    return subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT,
        capture_output=True, text=True).stdout.strip()


def _sha256(path) -> str | None:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--smollm2", default=DEFAULT_MODEL)
    ap.add_argument("--gpt2", default="/tmp/flagos_tiny_gpt2")
    ap.add_argument("--device", default=os.environ.get(
        "ASCEND_C2_DEVICE", "2"))
    ap.add_argument("--out", default=str(
        HERE / "out" / "ascend910_dense_c2.json"))
    args = ap.parse_args()

    _setup_env(args.device)
    from common.device import load_profile
    profile = load_profile("ascend910-c2-vllm")

    payload = {
        "schema": 1,
        "op": "ascend910-dense-p0-c2",
        "issues": [72],
        "profile": profile.name,
        "visible_devices_note": (
            f"ASCEND_RT_VISIBLE_DEVICES={args.device}（物理 chip {args.device};"
            " profile 锁默认卡 0 当日被其他租户 DeepSeek 服务占用, 改用空闲卡"),
        "dispatch_key": "PrivateUse1",
        "a1_ops": OPS,
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT,
            capture_output=True, text=True).stdout.strip(),
        "git_dirty": bool(_git_status()),
        "dirty_files": _git_status(),
        "source_sha256": {
            "collector": _sha256(Path(__file__)),
            "harness": _sha256(ROOT / "tests" / "framework_level"
                               / "_aten_harness.py"),
            "runner": _sha256(ROOT / "tests" / "framework_level"
                              / "_aten_runner.py"),
            "sitecustomize": _sha256(ROOT / "injection" / "sitecustomize.py"),
            "a1_aten_ops": _sha256(ROOT / "injection" / "a1_aten_ops.py"),
        },
        "runs": {},
    }
    models = [("smollm2", args.smollm2), ("gpt2", args.gpt2)]
    for name, path in models:
        if not Path(path, "config.json").is_file():
            payload["runs"][name] = {
                "skipped": f"模型不存在: {path}",
                "error": "required model missing",
                "output_match": False,
                "evidence": {"complete": False},
                "probe_eval": {"all_pass": False},
            }
            continue
        payload["runs"][name] = _run_one(profile, path)

    verdicts = {}
    for op in OPS:
        gens = [payload["runs"].get(n, {}).get("per_op", {})
                .get(op, {}).get("generation_hits", 0)
                for n in ("smollm2", "gpt2")]
        engines = [payload["runs"].get(n, {}).get("per_op", {})
                   .get(op, {}).get("engine_hits", 0)
                   for n in ("smollm2", "gpt2")]
        tokens_ok = all(payload["runs"].get(n, {}).get("output_match")
                        if "skipped" not in payload["runs"].get(n, {})
                        else True for n in ("smollm2", "gpt2"))
        if not tokens_ok:
            verdict = "FAIL"
        elif any(g > 0 for g in gens):
            verdict = "PASS-generation"
        elif any(e > 0 for e in engines):
            verdict = "routing-boundary-warmup-only"
        else:
            verdict = "routing-boundary-no-hit"
        verdicts[op] = {
            "verdict": verdict,
            "generation_hits": dict(zip(("smollm2", "gpt2"), gens)),
            "engine_hits": dict(zip(("smollm2", "gpt2"), engines)),
            "note": _ROUTING_NOTE.get(op, ""),
        }
    payload["verdicts"] = verdicts
    payload["summary"] = {
        "tokens_match_all": all(
            r.get("output_match", True) for r in payload["runs"].values()
            if "skipped" not in r),
        "generation_consumed": [op for op, v in verdicts.items()
                                if v["verdict"] == "PASS-generation"],
        "routing_boundary": [op for op, v in verdicts.items()
                             if v["verdict"].startswith("routing-boundary")],
    }
    runs = list(payload["runs"].values())
    summary, status, reasons = _decide_status(runs, verdicts)
    payload["summary"] = summary
    payload["ok"] = status == "PASS"
    payload["status"] = status
    payload["failure_reasons"] = reasons

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(json.dumps({"summary": payload["summary"],
                      "status": payload["status"],
                      "failure_reasons": payload["failure_reasons"]},
                     ensure_ascii=False))
    print(f"saved -> {out}")
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
