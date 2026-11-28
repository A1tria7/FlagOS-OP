#!/usr/bin/env python3
"""thead-ppu 七算子 C2 证据采集（真实 vLLM EngineCore 双跑 × 双 consumer）。

issue #55 C2 要求: linear、两个 LayerNorm 路径、两个 Softmax 路径和
gelu 都要分别证明真实消费。consumer 组合:
  - tiny-Llama（中央 harness 默认模型）: linear / softmax / _softmax;
  - tiny-GPT-2（scripts/build_tiny_gpt2.py, nn.LayerNorm + gelu MLP）:
    layer_norm / native_layer_norm（layer_norm 直调显式走 .out 的成对
    链路, 双 ATen 入口同链路消费）/ gelu;
  - matmul: vLLM 引擎前向无自然消费点（注意力经后端路由, 线性层走
    aten::linear）→ A1_ENGINE_PROBE_OPS 引擎内定向探针（真实激活形态,
    baseline/injected 逐位对照, 计数 hit_times 归因 probe 窗口）。

注入口径: A1 基键 CUDA 直调（PR #59 基键直调机制, kernel.<op>_ppu_direct;
inference_mode 下 AutogradCUDA 零命中——known-issues #19.3; 基键口径的
autocast 覆盖边界仅存在于注入子进程, 生产注册不变）。

用法:
  CUDA_VISIBLE_DEVICES=10 python3 scripts/dense_c2_collect.py \
      [--device cuda:10] [--out-root ops]
产出: ops/<op>/reports/e2e_vllm_c2_thead-ppu-c2.json（每算子一份）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "tests" / "framework_level"), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

OPS = ["linear", "layer_norm", "native_layer_norm", "matmul",
       "softmax", "_softmax", "gelu"]
# issue C2 逐算子清单要求的引擎消费证明（matmul 引擎无自然消费点, 走探针）
ISSUE_C2_OPS = {"linear", "layer_norm", "native_layer_norm",
                "softmax", "_softmax", "gelu"}


def load_profile():
    from common.device import load_profile
    return load_profile("thead-ppu-c2")


def run_model(profile, model_path: str, device: str) -> dict:
    os.environ["FLAGOS_MODEL_PATH"] = model_path
    os.environ["FLAGOS_DEVICE"] = "thead-ppu-c2"
    os.environ["FLAGOS_A1_OPS"] = ",".join(OPS)
    os.environ["A1_DISPATCH_KEY"] = "CUDA"
    os.environ["A1_PLATFORM"] = "thead-ppu"
    os.environ["A1_ENGINE_PROBE_OPS"] = "matmul"
    os.environ["A1_PROBE_DEVICE"] = device
    # 计数逐次落盘（默认 0.25s 节流 + atexit 全量; EngineCore 退出时序
    # 下节流窗口内的命中会丢——实测 _softmax 级联 4 命中闪现丢失,
    # 2026-11-28; 采样级联命中数仅个位数, 逐次落盘开销可忽略）。
    os.environ["FLAGOS_C2_DUMP_INTERVAL_S"] = "0"
    # 清掉上次运行残留的模型路径缓存影响（ensure_model 每次读 env）
    from _aten_harness import run_real_vllm
    r = run_real_vllm(profile)
    r["model"] = model_path
    return r


def hits_of(counts: dict, op: str) -> int:
    return int(counts.get(op, 0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:10",
                    help="引擎卡（物理号; profile visible_devices 内）")
    ap.add_argument("--out-root", default=str(ROOT / "ops"))
    ap.add_argument("--llama", default="/tmp/flagos_tiny_llama")
    ap.add_argument("--gpt2", default="/tmp/flagos_tiny_gpt2")
    args = ap.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.device.split(":")[-1])
    profile = load_profile()
    if not Path(args.gpt2, "config.json").is_file():
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts" /
                                             "build_tiny_gpt2.py")],
                       check=True)

    print("[1/2] tiny-Llama 双跑 ...", flush=True)
    llama = run_model(profile, args.llama, args.device)
    print(f"  counts={({k: v for k, v in llama['counts'].items() if '.' not in k and '_hits_' not in k})} "
          f"match={llama['output_match']}", flush=True)
    print("[2/2] tiny-GPT-2 双跑 ...", flush=True)
    gpt2 = run_model(profile, args.gpt2, args.device)
    print(f"  counts={({k: v for k, v in gpt2['counts'].items() if '.' not in k and '_hits_' not in k})} "
          f"match={gpt2['output_match']}", flush=True)

    today = date.today().isoformat()
    written = []
    for op in OPS:
        h_llama, h_gpt2 = hits_of(llama["counts"], op), \
            hits_of(gpt2["counts"], op)
        probe = gpt2.get("probe") or {}
        probe_ok = bool(probe.get("all_match"))
        engine_hit = (h_llama > 0 or h_gpt2 > 0)
        required = op in ISSUE_C2_OPS
        ok = engine_hit if required else (engine_hit or probe_ok)
        assertions = {
            "engine_forward_hits_gt_0": engine_hit,
            "output_tokens_match": bool(llama["output_match"]
                                        and gpt2["output_match"]),
            "probe_bitwise_match": probe_ok,
        }
        status = "PASS" if ok else "FAIL"
        payload = {
            "op": op,
            "profile": "thead-ppu-c2",
            "consumer_type": "vllm-enginecore",
            "tier": "C2",
            "dispatch_key": "CUDA",
            "direct_call": "kernel.<op>_ppu_direct（基键直调, PR #59 机制）",
            "platform": "thead-ppu",
            "models": {
                "tiny-llama": {
                    "path": args.llama,
                    "engine_forward_hits": h_llama,
                    "output_match": llama["output_match"],
                    "latency_s": llama.get("latency_s"),
                },
                "tiny-gpt2": {
                    "path": args.gpt2,
                    "engine_forward_hits": h_gpt2,
                    "output_match": gpt2["output_match"],
                    "latency_s": gpt2.get("latency_s"),
                },
            },
            "engine_probe": probe if op == "matmul" else None,
            "assertions": assertions,
            "attribution": (
                "engine forward" if engine_hit and op != "matmul" else
                "engine in-process probe（引擎前向无自然消费点; "
                "真实激活形态, baseline/injected 逐位对照）"),
            "status": status,
            "date": today,
        }
        if op == "matmul":
            payload["notes"] = (
                "vLLM 引擎前向（tiny-Llama/GPT-2）不自然调用 aten::matmul"
                "（注意力经 vendor 后端路由, 线性层走 aten::linear 的 addmm/mm "
                "分解）→ C2 证据为引擎内定向消费探针: baseline/injected 同输入"
                "双跑输出逐位一致（A1_ENGINE_PROBE_OPS, 与 sdpa_math grad "
                "probe 同款进程内探针先例）; 模型前向消费待具备手工 attention "
                "的 consumer 模型后补跑。")
        out_dir = Path(args.out_root) / op / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "e2e_vllm_c2_thead-ppu-c2.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False)
                            + "\n")
        written.append(str(out_path.relative_to(ROOT)))
        print(f"{op}: llama_hits={h_llama} gpt2_hits={h_gpt2} "
              f"probe_ok={probe_ok} -> {status}")

    print("written:", written)
    failed = [op for op in OPS if json.loads(
        (Path(args.out_root) / op / "reports" /
         "e2e_vllm_c2_thead-ppu-c2.json").read_text())["status"] != "PASS"]
    print("FAILED ops:", failed if failed else "none")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
