#!/usr/bin/env python3
"""稠密组 C2 证据采集（真实 vLLM EngineCore 双跑 × 双 consumer, 平台可派生）。

平台与范围从环境派生（审阅 2026-12-03 第 2 点: 模块说明与实际行为一致,
不再硬编码 thead-ppu-c2——见「平台环境示例」）:
  - C2_FLAGOS_DEVICE: 设备 profile（缺省 thead-ppu-c2）
  - C2_A1_PLATFORM:   注入平台（缺省按 profile 派生: thead\*→thead-ppu;
                       p800/kunlunxin→p800-kunlunxin）
  - 算子范围: thead = 七算子（含 matmul 引擎探针, #35）; P800 = #64 六入口
    （matmul 归 #35, 不注册不探针）; GELU 路由启动前确定（P800 显式
    GELU_P800_IMPL=triton）并写入报告 payload（gelu_impl 字段）。

平台环境示例:
  # thead-ppu（缺省, 七算子）:
  CUDA_VISIBLE_DEVICES=10 python3 scripts/dense_c2_collect.py --device cuda:10
  # P800（六入口, 单卡口径）:
  C2_FLAGOS_DEVICE=p800-kunlunxin-gems5 C2_A1_PLATFORM=p800-kunlunxin \
  C2_A1_PROBE_DEVICE=cuda:0 GELU_P800_IMPL=triton USE_FLAGGEMS=0 \
  CUDA_VISIBLE_DEVICES=2 python3 scripts/dense_c2_collect.py --device cuda:2


issue #55 C2 要求: linear、两个 LayerNorm 路径、两个 Softmax 路径和
gelu 都要分别证明真实消费。consumer 组合:
  - tiny-Llama（中央 harness 默认模型）: linear / softmax / _softmax;
  - tiny-GPT-2（scripts/build_tiny_gpt2.py, nn.LayerNorm + gelu MLP）:
    layer_norm / native_layer_norm（layer_norm 直调显式走 .out 的成对
    链路, 双 ATen 入口同链路消费）/ gelu;
  - matmul: vLLM 引擎前向无自然消费点（注意力经后端路由, 线性层走
    aten::linear）→ **C2-routing-boundary**: 引擎内定向探针（真实激活
    形态, baseline/injected 逐位对照）, 生成/探针窗口分开归因——模型
    前向实际消费的完整 C2 待手工 attention consumer（评审 2026-11-30
    第 2 点）。

判定（评审 2026-11-30 第 1 点——判定必须能检出错误）:
  每算子 PASS 需同时满足 `decide_op`（纯函数, 单测覆盖）:
    1. 两模型 baseline/injected token 逐位一致（不一致必须 FAIL）;
    2. EngineCore worker 在生成窗口的命中 > 0（探针/主进程命中不算;
       matmul 为 routing-boundary, 以探针逐位对照 + 探针窗口命中判定）;
    3. 证据完整（双跑 token 非空、generate_window 存在、探针结果齐备）。
  复用仓库验收口径: scripts/c2_acceptance.py（采集成功 ≠ 验收通过;
  真实前向命中/阶段归因/证据完整性三轴）。

用法:
  CUDA_VISIBLE_DEVICES=10 python3 scripts/dense_c2_collect.py \
      [--device cuda:10] [--out-root ops]
产出: ops/<op>/reports/e2e_vllm_c2_<profile>.json（每算子一份——
文件名从实际 profile 派生: thead-ppu-c2 / p800-kunlunxin-gems5 …,
含双跑原始 token、按 PID/窗口拆分的命中记录、模型与提交版本）
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "tests" / "framework_level"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

OPS = ["linear", "layer_norm", "native_layer_norm", "matmul",
       "softmax", "_softmax", "gelu"]
# issue C2 逐算子清单要求的引擎消费证明（matmul 引擎无自然消费点 →
# C2-routing-boundary, 见 decide_op）
ISSUE_C2_OPS = {"linear", "layer_norm", "native_layer_norm",
                "softmax", "_softmax", "gelu"}
# routing-boundary: matmul（引擎前向无自然消费点→定向探针）;
# softmax/_softmax（vLLM v1 采样路径 gumbel/log_softmax 不经
# aten::softmax——引擎消费位于 warmup 前向, 生成路由边界, 评审
# 2026-11-30 第二轮第 1 点）
ROUTING_BOUNDARY_OPS = {"matmul", "softmax", "_softmax"}


def decide_op(*, tokens_match_llama: bool, tokens_match_gpt2: bool,
              worker_engine_hits: int, evidence_complete: bool,
              worker_generation_hits: int = 0,
              probe_bitwise_match: bool = True,
              probe_window_hits: int = 0,
              required_engine_consumer: bool = True,
              generation_phase_note: str = "",
              baseline_counts_llama: dict | None = None,
              baseline_counts_gpt2: dict | None = None) -> dict:
    """单算子 C2 判定（纯函数——评审要求: 判定必须能检出错误）。

    必需引擎消费算子（issue 六项）: 两模型 token 逐位一致 + EngineCore
    worker **生成窗口**命中 > 0 + 证据完整。**完整 C2 必须有生成命中**
    （复审 2026-11-30 第二轮: 仅 warmup/收尾有命中 → FAIL——warmup
    命中只证明注册存在, 不构成生成阶段消费）。生成路由边界（消费方
    采样路径不经该入口）的算子按 routing-boundary 单列。
    routing-boundary 算子（matmul: 探针; softmax/_softmax: 引擎 warmup
    前向消费——生成路由边界, vLLM v1 采样路径 gumbel/log_softmax 不经
    aten::softmax）: 引擎 worker 命中 > 0（ warmup/生成任一, 如实归因）
    + token 逐位一致 + 证据完整（不计为完整 C2）。
    任一核心条件不满足 → FAIL（token 不一致必须失败, 无豁免）。
    """
    failures: list[str] = []
    warnings: list[str] = []
    if not tokens_match_llama:
        failures.append("tokens: tiny-Llama baseline/injected 不一致")
    if not tokens_match_gpt2:
        failures.append("tokens: tiny-GPT-2 baseline/injected 不一致")
    if not evidence_complete:
        failures.append("evidence: 证据不完整（token 非空/生成窗口/探针结果）")
    if required_engine_consumer:
        if worker_engine_hits <= 0:
            failures.append(
                f"hit: EngineCore worker 引擎消费命中={worker_engine_hits}"
                "（探针/主进程命中不构成真实前向消费——c2_acceptance 口径）")
        elif worker_generation_hits <= 0:
            failures.append(
                f"hit: 生成阶段命中={worker_generation_hits}"
                "（仅 warmup/收尾有命中——完整 C2 必须有生成命中; "
                f"{generation_phase_note}）")
    else:
        if worker_engine_hits <= 0 and probe_window_hits <= 0:
            failures.append(
                "hit: EngineCore worker 命中=0 且探针窗口命中=0"
                "（routing-boundary 算子需引擎侧命中）")
        if not probe_bitwise_match and probe_window_hits + \
                worker_engine_hits > 0:
            failures.append("probe: 探针 baseline/injected 非逐位一致")
    # 基线污染判定（审阅 2026-12-10 第 1 点: 基线命中 > 0 = 注入泄漏,
    # 任一模型命中即该算子判 FAIL, 并点名模型与计数）
    for model, counts in (("tiny-llama", baseline_counts_llama),
                          ("tiny-gpt2", baseline_counts_gpt2)):
        if counts and any(isinstance(v, (int, float)) and v > 0
                           for v in counts.values()):
            failures.append(
                f"baseline: {model} 基线实测命中 {counts} > 0"
                "（注入泄漏进基线——零注入口径被破坏）")
    return {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "warnings": warnings,
        "routing_boundary": not required_engine_consumer,
    }


def load_profile():
    from common.device import load_profile
    # 平台可经 C2_FLAGOS_DEVICE 覆盖（缺省 thead-ppu-c2; P800 复用同一
    # 采集器: C2_FLAGOS_DEVICE=p800-kunlunxin-gems5 C2_A1_PLATFORM=p800-kunlunxin）
    return load_profile(os.environ.get("C2_FLAGOS_DEVICE", "thead-ppu-c2"))


def _c2_platform(c2_profile: str) -> str:
    """profile 名 → 注入平台名（审阅 2026-12-03 第 1 点: 只传 profile 时
    执行层平台不得默认 thead-ppu——须与报告一致）。"""
    if c2_profile.startswith("thead"):
        return "thead-ppu"
    if c2_profile.startswith("p800") or "kunlunxin" in c2_profile:
        return "p800-kunlunxin"
    return "thead-ppu"


def run_model(profile, model_path: str, device: str,
              c2_profile: str = "thead-ppu-c2",
              platform: str | None = None) -> dict:
    # platform 由 main 的单次解析传入（与报告同源）; 兼容旧调用自行派生
    platform = platform or _c2_platform(c2_profile)
    # 算子范围与报告一致（审阅 2026-12-03 第 1 点: 此前执行层固定七项
    # 注册而报告只写六项; P800 限定 #64 六入口, matmul 归 #35）
    ops_scope = [o for o in OPS if o in ISSUE_C2_OPS] \
        if platform == "p800-kunlunxin" else OPS
    os.environ["FLAGOS_MODEL_PATH"] = model_path
    os.environ["FLAGOS_DEVICE"] = c2_profile
    os.environ["FLAGOS_A1_OPS"] = ",".join(ops_scope)
    os.environ["A1_DISPATCH_KEY"] = "CUDA"
    os.environ["A1_PLATFORM"] = platform
    if platform == "thead-ppu":
        # matmul 引擎内定向探针为 thead/#35 范围; P800 不启用
        os.environ["A1_ENGINE_PROBE_OPS"] = "matmul"
        os.environ["A1_PROBE_DEVICE"] = os.environ.get(
            # 单可见部署（CVD=<物理号>）下 torch 序号只有 cuda:0——探针设备
            # 可覆盖以匹配可见集（缺省保持 thead 语义: cuda:<物理号>）
            "C2_A1_PROBE_DEVICE", device)
    else:
        os.environ.pop("A1_ENGINE_PROBE_OPS", None)
        # GELU 路由在启动前确定并写入报告（审阅 2026-12-03 第 1 点:
        # CUDA 基键 + 默认 native 会在调用时触发防重入错误——P800 采集
        # 显式启用 Triton（144/144 全绿路径））
        os.environ["GELU_P800_IMPL"] = "triton"
    # 计数逐次落盘（默认 0.25s 节流 + atexit 全量; EngineCore 退出时序
    # 下节流窗口内的命中会丢——实测 _softmax 级联 4 命中闪现丢失,
    # 2026-11-28; 采样级联命中数仅个位数, 逐次落盘开销可忽略）。
    os.environ["FLAGOS_C2_DUMP_INTERVAL_S"] = "0"
    from _aten_harness import run_real_vllm
    r = run_real_vllm(profile)
    r["model"] = model_path
    return r


def _window_split(hit_records: list, window: list | None,
                  runner_pid: int | None = None) -> dict:
    """按 PID 与窗口三段归因 {op: {pid: {warmup, generation, post, total}}}。

    hit_times 为 epoch 秒（主机时钟, 与 runner 的 generate_window 同钟）。
    runner 主进程（pid == runner_pid）单独成桶（其命中 = harness 编排/
    引擎内探针, 不计入引擎消费）; EngineCore worker 按 < 窗口起点
    （init/warmup）、窗口内（生成）、> 窗口终点（收尾）三段归因。
    """
    split: dict[str, dict] = {}
    w0 = window[0] if window else None
    w1 = window[1] if window else None
    for rec in hit_records:
        op = rec.get("op")
        pid = rec.get("pid")
        if not op or pid is None:
            continue
        entry = split.setdefault(op, {}).setdefault(
            str(pid), {"warmup_init": 0, "generation": 0, "post_gen": 0,
                       "runner_probe": 0, "total": 0})
        for t in rec.get("hit_times") or []:
            entry["total"] += 1
            if runner_pid is not None and pid == runner_pid:
                entry["runner_probe"] += 1
            elif w0 is None or w1 is None:
                entry["generation"] += 1
            elif t < w0:
                entry["warmup_init"] += 1
            elif t <= w1:
                entry["generation"] += 1
            else:
                entry["post_gen"] += 1
    return split


def worker_engine_hits(split: dict, op: str, runner_pid=None) -> tuple:
    """EngineCore worker 引擎消费命中（warmup + 生成; runner 主进程
    探针除外）→ (engine_total, generation_only)。"""
    engine = 0
    generation = 0
    for pid, w in (split.get(op) or {}).items():
        if runner_pid is not None and str(pid) == str(runner_pid):
            continue          # runner 主进程: 编排/探针命中
        engine += int(w.get("warmup_init") or 0) + \
            int(w.get("generation") or 0) + int(w.get("post_gen") or 0)
        generation += int(w.get("generation") or 0)
    return engine, generation


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:10",
                    help="引擎卡（物理号; profile visible_devices 内）")
    ap.add_argument("--out-root", default=str(ROOT / "ops"))
    ap.add_argument("--llama", default="/tmp/flagos_tiny_llama")
    ap.add_argument("--gpt2", default="/tmp/flagos_tiny_gpt2")
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.device.split(":")[-1])
    # 平台派生（审阅 2026-12-03 第 2 点）: profile/平台/输出文件名/算子
    # 范围均从实际 profile 派生, 不再硬编码 thead-ppu-c2——避免 P800
    # 采集覆盖仓库现有平头哥报告, 且 P800 范围限定为 #64 的六个入口
    #（matmul 由 #35 跟踪, 不在本批）。
    c2_profile = os.environ.get("C2_FLAGOS_DEVICE", "thead-ppu-c2")
    # 单次平台解析（审阅 2026-12-05 第 2 点: main 与 run_model 复用同一次
    # 解析——此前两处 fallback 不一致, 仅设 profile 时报告(thead)与
    # 执行(p800)分叉）
    c2_platform = os.environ.get("C2_A1_PLATFORM") or _c2_platform(c2_profile)
    if c2_platform == "thead-ppu":
        ops_scope = OPS                      # 七算子（含 matmul 探针, #35）
        direct_suffix = "_ppu_direct"
    else:
        ops_scope = [o for o in OPS if o in ISSUE_C2_OPS]   # #64 六入口
        direct_suffix = "_p800_direct"
    profile = load_profile()
    if not Path(args.gpt2, "config.json").is_file():
        subprocess.run([sys.executable,
                        str(ROOT / "scripts" / "build_tiny_gpt2.py")],
                       check=True)

    print("[1/2] tiny-Llama 双跑 ...", flush=True)
    llama = run_model(profile, args.llama, args.device,
                      c2_profile=c2_profile, platform=c2_platform)
    print(f"  counts={llama['counts']} match={llama['output_match']}",
          flush=True)
    print("[2/2] tiny-GPT-2 双跑 ...", flush=True)
    gpt2 = run_model(profile, args.gpt2, args.device,
                     c2_profile=c2_profile, platform=c2_platform)
    print(f"  counts={gpt2['counts']} match={gpt2['output_match']}",
          flush=True)

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True,
                                timeout=10).stdout.strip()
    except Exception:
        commit = "unknown"

    # 窗口归因（评审第 2 点）: runner 主进程命中（harness 编排/引擎内
    # 探针）与 EngineCore worker 引擎消费（warmup/生成/收尾）分开记录
    llama_split = _window_split(llama.get("hit_records") or [],
                                llama.get("generate_window"),
                                llama.get("runner_pid"))
    gpt2_split = _window_split(gpt2.get("hit_records") or [],
                               gpt2.get("generate_window"),
                               gpt2.get("runner_pid"))

    today = date_today()
    written, failed_ops = [], []
    evidence_ok = evidence_complete(llama) and evidence_complete(gpt2)
    for op in ops_scope:
        boundary = op in ROUTING_BOUNDARY_OPS
        split_op = {"tiny-llama": llama_split.get(op) or {},
                    "tiny-gpt2": gpt2_split.get(op) or {}}
        eng_llama, gen_llama = worker_engine_hits(llama_split, op,
                                                  llama.get("runner_pid"))
        eng_gpt2, gen_gpt2 = worker_engine_hits(gpt2_split, op,
                                                gpt2.get("runner_pid"))
        probe = gpt2.get("probe") or {}
        probe_ok = bool(probe.get("all_match")) if op == "matmul" else True
        probe_hits = 0
        for pid_w in list(split_op["tiny-llama"].values()) + \
                list(split_op["tiny-gpt2"].values()):
            probe_hits += int(pid_w.get("runner_probe") or 0)
        gen_note = ""
        if op in ("softmax", "_softmax"):
            gen_note = ("vLLM v1 采样路径 gumbel/log_softmax 不经 "
                        "aten::softmax——贪心与有种子温度采样均不产生"
                        " softmax 生成阶段命中")
        verdict = decide_op(
            tokens_match_llama=bool(llama["output_match"]),
            tokens_match_gpt2=bool(gpt2["output_match"]),
            worker_engine_hits=max(eng_llama, eng_gpt2),
            worker_generation_hits=max(gen_llama, gen_gpt2),
            evidence_complete=evidence_ok,
            probe_bitwise_match=probe_ok,
            probe_window_hits=probe_hits,
            required_engine_consumer=not boundary,
            generation_phase_note=gen_note,
            # 基线实测计数传入最终验收（审阅 2026-12-10 第 1 点:
            # 基线命中 > 0 → 判 FAIL 并点名模型与计数）
            baseline_counts_llama=llama.get("baseline_counts"),
            baseline_counts_gpt2=gpt2.get("baseline_counts"),
        )
        payload = {
            "op": op,
            "profile": c2_profile,
            "consumer_type": "vllm-enginecore",
            "tier": "C2" if not boundary else "C2-routing-boundary",
            "dispatch_key": "CUDA",
            "direct_call": f"kernel.<op>{direct_suffix}（基键直调, "
                           f"平台 {c2_platform}）",
            "platform": c2_platform,
            # GELU 路由在启动前确定（审阅 2026-12-03 第 1 点）: P800
            # 基键采集显式 Triton（144/144 全绿路径）, 写入报告供复审
            **({"gelu_impl": os.environ.get("GELU_P800_IMPL", "native")}
               if c2_platform == "p800-kunlunxin" else {}),
            "commit": commit,
            "collected_at": datetime.now(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"),
            "models": {
                "tiny-llama": {
                    "path": args.llama,
                    "engine_worker_hits": eng_llama,
                    "generation_window_hits": gen_llama,
                    "output_match": llama["output_match"],
                    "baseline_counts": llama.get("baseline_counts") or {},
                    "baseline_zero_injection": llama.get(
                        "baseline_zero_injection", True),
                    "tokens_baseline": llama["tokens"]["baseline"],
                    "tokens_injected": llama["tokens"]["injected"],
                    "latency_s": llama.get("latency_s"),
                },
                "tiny-gpt2": {
                    "path": args.gpt2,
                    "engine_worker_hits": eng_gpt2,
                    "generation_window_hits": gen_gpt2,
                    "output_match": gpt2["output_match"],
                    "baseline_counts": gpt2.get("baseline_counts") or {},
                    "baseline_zero_injection": gpt2.get(
                        "baseline_zero_injection", True),
                    "tokens_baseline": gpt2["tokens"]["baseline"],
                    "tokens_injected": gpt2["tokens"]["injected"],
                    "latency_s": gpt2.get("latency_s"),
                },
            },
            "hit_attribution": {
                "note": "按 PID 与窗口三段拆分（warmup_init < 生成窗口 ≤ "
                        "post_gen）; runner 主进程（runner_probe 桶）为 "
                        "harness 编排/引擎内探针命中, 不计入引擎消费",
                "by_pid": split_op,
            },
            "engine_probe": probe if op == "matmul" else None,
            "verdict": verdict,
            "assertions": {
                "tokens_match_both_models": bool(
                    llama["output_match"] and gpt2["output_match"]),
                "worker_engine_hits_gt_0": (
                    max(gen_llama, gen_gpt2) > 0) if not boundary
                    else probe_hits > 0,
                "probe_bitwise_match": probe_ok,
                "evidence_complete": evidence_ok,
            },
            "status": verdict["status"],
            "date": today,
        }
        if op == "matmul":
            payload["notes"] = (
                "C2-routing-boundary: vLLM 引擎前向（tiny-Llama/GPT-2）不自然"
                "调用 aten::matmul（注意力经 vendor 后端路由, 线性层走 "
                "aten::linear 的 addmm/mm 分解）→ 本证据为引擎内定向消费探针"
                "（A1_ENGINE_PROBE_OPS, 与 sdpa_math grad probe 同款进程内探针"
                "先例）; 探针命中按窗口单列, 不计入生成窗口。完整 C2 需在模型"
                "前向实际消费 aten::matmul 的用例（手工 attention consumer）,"
                "附 worker 命中与输出对照后升级。")
        out_dir = Path(args.out_root) / op / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"e2e_vllm_c2_{c2_profile}.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False)
                            + "\n")
        try:    # out-root 可在仓库外（回归/临时目录用法, 审阅 2026-12-03）
            written.append(str(out_path.relative_to(ROOT)))
        except ValueError:
            written.append(str(out_path))
        if verdict["status"] != "PASS":
            failed_ops.append(op)
        print(f"{op}: engine_hits(llama/gpt2)={eng_llama}/{eng_gpt2} "
              f"probe_hits={probe_hits} -> {verdict['status']}"
              + (f" {verdict['failures']}" if verdict["failures"] else ""))

    print("written:", written)
    print("FAILED ops:", failed_ops if failed_ops else "none")
    return 1 if failed_ops else 0


def date_today() -> str:
    from datetime import date
    return date.today().isoformat()


def evidence_complete(run: dict) -> bool:
    """证据完整性（c2_acceptance 口径: 数值比较的前置条件）。"""
    tokens = run.get("tokens") or {}
    b, i = tokens.get("baseline"), tokens.get("injected")
    if not b or not i:
        return False
    if any((not seq) for seq in b) or any((not seq) for seq in i):
        return False
    return bool(run.get("generate_window"))


if __name__ == "__main__":
    raise SystemExit(main())
